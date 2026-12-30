from distributed_kv_manager.engine.v1.fixed_decode import selection


def test_first_token_stays_on_the_prefill_kernel():
    plan=[0,1,2,3],[0,8192,16384,24576],[11,12,4]
    prompts=[8191*16+11,8191*16+11,8191*16+5]
    assert selection(plan,prompts)==((1,1,8192,12),)
    assert not selection(plan,[131072]*3)


def test_mixed_step_selection_preserves_input_offsets():
    plan=[0,31,32,34,35],[0,8192,16384,24576,32768],[1,6,2,1]
    assert selection(plan,[131057,131056,131058,131055])==((1,31,8192,6),(3,34,8192,1))
    assert selection(plan,[131057,131056,131058])==()
    assert not selection(([0,1],[0,32],[4]),[125])
    assert not selection(([0,1],[0,8192],[0]),[125])


def test_mixed_prefix_lengths_do_not_recompute_all_rows():
    lengths=[16385,24577,32769,49153]
    pages=[0]
    for n in lengths:
        pages.append(pages[-1]+(n+15)//16)
    plan=[0,1,2,3,4],pages,[1]*4
    assert len(selection(plan,[n-1 for n in lengths]))==4
    assert not selection(plan,lengths)
    assert not selection(([0,1],[0,1024],[15]),[16382])
    assert selection(([0,1],[0,1024],[16]),[16383])==((0,0,1024,16),)
