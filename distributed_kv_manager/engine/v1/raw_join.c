#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <string.h>

/* Staging slots stay borrowed by the calling thread. Buffers are exported
 * for the entire copy, and the result cannot escape before it is complete. */
static PyObject *join_raw(PyObject *module, PyObject *args) {
    Py_buffer a = {0}, b = {0}, c = {0};
    if (!PyArg_ParseTuple(args, "y*y*|y*:join_raw", &a, &b, &c))
        return NULL;
    PyObject *out = NULL;
    if (a.len < 0 || b.len < 0 || c.len < 0 ||
        a.len > PY_SSIZE_T_MAX - b.len || a.len + b.len > PY_SSIZE_T_MAX - c.len) {
        PyErr_SetString(PyExc_OverflowError, "KV record too large");
        goto done;
    }
    out = PyBytes_FromStringAndSize(NULL, a.len + b.len + c.len);
    if (out) {
        char *dst = PyBytes_AS_STRING(out);
        Py_BEGIN_ALLOW_THREADS
        if (a.len) memcpy(dst, a.buf, a.len);
        if (b.len) memcpy(dst + a.len, b.buf, b.len);
        if (c.len) memcpy(dst + a.len + b.len, c.buf, c.len);
        Py_END_ALLOW_THREADS
    }
done:
    if (c.obj) PyBuffer_Release(&c);
    PyBuffer_Release(&b);
    PyBuffer_Release(&a);
    return out;
}

static PyMethodDef funcs[] = {
    {"join_raw", join_raw, METH_VARARGS, "Copy header and borrowed KV into owned bytes."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mod = {
    PyModuleDef_HEAD_INIT, "_raw_join", NULL, -1, funcs
};

PyMODINIT_FUNC PyInit__raw_join(void) {
    return PyModule_Create(&mod);
}
