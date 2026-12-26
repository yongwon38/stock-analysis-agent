"""HR-CHIN v1.0: hierarchical residual CHIN without a teacher (docs/research/tchin_v2/HR-CHIN_v1.0_*).

    core       out-of-fold walk, robust selection, past-only shrinkage       (spec: selection/, calibration/)
    features   linear, spline, signed pair, lag dyad, regime designs         (spec: features/)
    solvers    ridge, elastic net, group lasso on one Gram matrix            (spec: models/baselines)
    neural     additive head, learned low-rank pairs, contextual gate        (spec: models/hierarchical)
    single     the stages H0..H5 and their controls for one stock
    panel      pooled / partially pooled ridge and the panel pair model      (spec: models/panel, data/universe)
    synthetic  planted signals                                               (spec: experiments/synthetic)
    evaluate   paired evaluation, ledger check and report                    (spec: evaluation/, serving/)
    reproduce       D0: R0 and R1-sparse again on both input sets
    r1_selection    D1/D2: how the settings of R1 are chosen
    representation  how much of each planted signal a basis can hold
    panel_report    comparisons of the panel stages
    pick            buying the best ranked members of the panel, after costs
    band            trading one stock only when the forecast exceeds the cost
    after_hours     the same rule filled at the after-hours closing price
"""
