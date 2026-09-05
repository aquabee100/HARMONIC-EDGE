from harmonic_coop.final_policy import final_policy_kwargs

def test_final_policy_is_pairwise_and_screened_only_for_harmonic():
    h=final_policy_kwargs('harmonic'); p=final_policy_kwargs('particular')
    assert h['pairwise_refinement'] and p['pairwise_refinement']
    assert h['max_pairwise_passes']==2 == p['max_pairwise_passes']
    assert h['particular_screened_placement'] is True
    assert p['particular_screened_placement'] is False
    assert h['final_solver_tol']==2e-5

def test_wall_clock_policy():
    assert final_policy_kwargs('harmonic',timeline_mode='wall_clock')['timeline_mode']=='wall_clock'
