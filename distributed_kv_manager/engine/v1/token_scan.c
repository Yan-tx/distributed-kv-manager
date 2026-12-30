/* CPython-only fast paths. No borrowed pointer survives this call or the GIL.
 * Fall back on any input outside this API's flat signed-int32 token domain. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

static long scan_ids(PyObject *ids) {
    if (!PyList_CheckExact(ids)) return -1;
    long highest = 0;
    const Py_ssize_t n = PyList_GET_SIZE(ids);
    for (Py_ssize_t j = 0; j < n; ++j) {
        PyObject *x = PyList_GET_ITEM(ids, j);
        if (!PyLong_CheckExact(x)) return -1;
        int overflow = 0;
        long v = PyLong_AsLongAndOverflow(x, &overflow);
        if (overflow || v < 0 || v > INT32_MAX) return -1;
        if (v > highest) highest = v;
    }
    return highest;
}

static PyObject *valid_ids(PyObject *self, PyObject *ids) {
    return PyBool_FromLong(scan_ids(ids) >= 0);
}

static PyObject *max_id(PyObject *self, PyObject *ids) {
    long highest = scan_ids(ids);
    if (highest < 0) Py_RETURN_NONE;
    return PyLong_FromLong(highest);
}

static PyObject *prefix(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOn", &a, &b, &n)) return NULL;
    if (!PyList_CheckExact(a) || !PyList_CheckExact(b)) Py_RETURN_NONE;
    if (n < 0 || n > PyList_GET_SIZE(a) || n > PyList_GET_SIZE(b)) Py_RETURN_FALSE;
    /* The API reuses exact immutable integer references on a validated
     * hit. Compare their complete pointer ranges under the GIL, never a
     * sampled key. Independently decoded equal integers still go through
     * the original value comparison. No pointers outlive this call. */
    if (n >= 4096 && (size_t)n <= SIZE_MAX / sizeof(PyObject *) &&
        memcmp(PySequence_Fast_ITEMS(a), PySequence_Fast_ITEMS(b),
               (size_t)n * sizeof(PyObject *)) == 0)
        Py_RETURN_TRUE;
    while (n > 0) {
        --n;
        PyObject *l = PyList_GET_ITEM(a, n), *r = PyList_GET_ITEM(b, n);
        if (l == r) continue;
        if (!PyLong_CheckExact(l) || !PyLong_CheckExact(r)) Py_RETURN_NONE;
        int eq = PyObject_RichCompareBool(l, r, Py_EQ);
        if (eq < 0) return NULL;
        if (!eq) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

/* Compare all bytes of two contiguous active rectangles. The Python
 * caller checks the dtype and row count as well. The views are held under
 * the GIL and never cached. The input batch has a synchronous single writer. */
static PyObject *same_table(PyObject *self, PyObject *args) {
    PyObject *a, *b;
    Py_buffer x, y;
    if (!PyArg_ParseTuple(args, "OO", &a, &b)) return NULL;
    if (PyObject_GetBuffer(a, &x, PyBUF_C_CONTIGUOUS) < 0) return NULL;
    if (PyObject_GetBuffer(b, &y, PyBUF_C_CONTIGUOUS) < 0) {
        PyBuffer_Release(&x);
        return NULL;
    }
    int same = x.ndim == 2 && y.ndim == 2 && x.itemsize == 4 && y.itemsize == 4 &&
               x.shape[0] == y.shape[0] && x.shape[1] == y.shape[1] &&
               x.len > 0 && x.len == y.len && memcmp(x.buf, y.buf, x.len) == 0;
    PyBuffer_Release(&y);
    PyBuffer_Release(&x);
    return PyBool_FromLong(same);
}

/* Read the actual CPython slot descriptor under the GIL. No raw layout
 * assumptions, refcount writes to KV records, or calls to user getters. */
static PyObject *live_keys(PyObject *self, PyObject *args) {
    PyObject *slot, *pages, *keys;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "OOOn", &slot, &pages, &keys, &n)) return NULL;
    if (!Py_IS_TYPE(slot, &PyMemberDescr_Type) ||
        !PyList_CheckExact(pages) || !PyList_CheckExact(keys)) Py_RETURN_NONE;
    if (n < 0 || n > PyList_GET_SIZE(pages) || n > PyList_GET_SIZE(keys))
        Py_RETURN_FALSE;
    PyTypeObject *cls = PyDescr_TYPE(slot);
    descrgetfunc get = Py_TYPE(slot)->tp_descr_get;
    if (!get) Py_RETURN_NONE;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *page = PyList_GET_ITEM(pages, i);
        if (!Py_IS_TYPE(page, cls)) Py_RETURN_NONE;
        PyObject *key = get(slot, page, (PyObject *)cls);
        if (!key) return NULL;
        int ok = key != Py_None && key == PyList_GET_ITEM(keys, i);
        Py_DECREF(key);
        if (!ok) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

/* Read-only accounting for an exact list of native CPython slot records.
 * Never cache a refcount. Queue edits, refcounts and ownership stay in vLLM. */
static PyObject *evictable(PyObject *self, PyObject *args) {
    PyObject *ref, *null, *pages;
    if (!PyArg_ParseTuple(args, "OOO", &ref, &null, &pages)) return NULL;
    if (!Py_IS_TYPE(ref, &PyMemberDescr_Type) ||
        !Py_IS_TYPE(null, &PyMemberDescr_Type) ||
        PyDescr_TYPE(ref) != PyDescr_TYPE(null) ||
        !PyList_CheckExact(pages)) Py_RETURN_NONE;
    PyTypeObject *cls = PyDescr_TYPE(ref);
    descrgetfunc get = Py_TYPE(ref)->tp_descr_get;
    if (!get) Py_RETURN_NONE;
    Py_ssize_t n = PyList_GET_SIZE(pages), total = 0;
    for (Py_ssize_t i=0; i<n; ++i) {
        PyObject *page = PyList_GET_ITEM(pages, i);
        if (!Py_IS_TYPE(page, cls)) Py_RETURN_NONE;
        PyObject *count = get(ref, page, (PyObject *)cls);
        if (!count) return NULL;
        int exact = PyLong_CheckExact(count);
        int nonzero = exact ? PyObject_IsTrue(count) : 0;
        Py_DECREF(count);
        if (!exact) Py_RETURN_NONE;
        if (nonzero < 0) return NULL;
        if (nonzero) continue;
        PyObject *empty = get(null, page, (PyObject *)cls);
        if (!empty) return NULL;
        int flag = PyBool_Check(empty);
        if (empty == Py_False) ++total;
        Py_DECREF(empty);
        if (!flag) Py_RETURN_NONE;
    }
    return PyLong_FromSsize_t(total);
}

static PyMethodDef methods[] = {
    {"evictable", evictable, METH_VARARGS, "Read current evictable count from native slots."},
    {"live_keys", live_keys, METH_VARARGS, "Verify every live KV key by identity."},
    {"max_id", max_id, METH_O, "Non-negative int32 maximum with default zero, else None."},
    {"same_table", same_table, METH_VARARGS, "Compare two complete int32 table rectangles."},
    {"valid_ids", valid_ids, METH_O, "Strict non-negative int32 tokens."},
    {"prefix", prefix, METH_VARARGS, "Exact list prefix without temporary slices."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_dkv_token_scan", NULL, -1, methods
};
PyMODINIT_FUNC PyInit__dkv_token_scan(void) { return PyModule_Create(&module); }
