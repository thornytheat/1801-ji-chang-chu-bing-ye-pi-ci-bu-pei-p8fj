import math
from datetime import datetime, timezone
from glycol_watch.tow_drift.service import (deice_fit_breaks,deice_hist_counts,deice_psi,deice_watch,
    deice_largest_contributors,deice_area_drift_verdicts,deice_shift_alert_index,
    deice_observable_shift_alerts)
from glycol_watch.tow_drift.contracts import deice_VERDICT_STATES
from glycol_watch.frost_curve.service import deice_signal_row
from glycol_watch.blend_ticket.contracts import deice_Record
from glycol_watch.profile import deice_AREA_NAMES


def test_constant_baseline_keeps_off_center_buckets():
    reference=[12.]*20
    cuts=deice_fit_breaks(reference)
    assert len(cuts)==2
    assert deice_hist_counts(reference,cuts).tolist()==[0,20,0]
    assert deice_hist_counts([11.,12.,15.],cuts).tolist()==[1,1,1]


def test_psi_empty_live_is_defined():
    assert deice_psi([0,15,5],[0,0,0])==0
    assert deice_psi([0,15,5],[0,15,5])==0


def test_psi_compares_known_distribution():
    expected=(8.5/10-1.5/10)*math.log(8.5/1.5)+(1.5/10-8.5/10)*math.log(1.5/8.5)
    assert math.isclose(deice_psi([1,8],[8,1]),expected)


def test_area_totals_are_reconciled(session):
    report=session.shift.public()
    assert sum(row['current'] for row in report['areas'])==report['live_count']
    assert sum(row['outside'] for row in report['areas'])==report['outside']
    assert all(sum(deice_entry['current_buckets'])==report['live_count'] for deice_entry in report['features'])


def test_missing_live_batch_does_not_raise_alarm(session):
    reference=[deice_signal_row(row) for row in session.replay.fit.booked]
    deice_empty=deice_watch(reference,(),session.geometry)
    assert deice_empty.level=='EMPTY' and deice_empty.reviewed==0
    assert all(value.divergence==0 for value in deice_empty.features)


def test_report_preserves_training_fences(session):
    reference=[deice_signal_row(row) for row in session.replay.fit.booked]
    deice_empty=deice_watch(reference,(),session.geometry)
    deice_full=deice_largest_contributors(session.shift,take=8)
    deice_limits={deice_entry.column:deice_entry.cuts for deice_entry in deice_empty.features}
    assert all(tuple(deice_entry['cuts'])==deice_limits[deice_entry['feature']] for deice_entry in deice_full)


def test_area_drill_down_preserves_only_same_work_area(session):
    from glycol_watch.tow_drift.service import deice_conditional_population
    reference=session.training
    live=tuple(session.live_signals.values())
    report=deice_conditional_population(session.shift,reference,live)
    assert sum(row['source'] for row in report)==len(reference)
    assert sum(row['present'] for row in report)==len(live)
    for deice_subset in report:
        assert len(deice_subset['variables'])==8
        for deice_variable in deice_subset['variables']:
            assert deice_variable['excess']==deice_variable['conditional_psi']-deice_variable['global_psi']


def test_composition_variation_has_exact_limit(session):
    from glycol_watch.tow_drift.service import deice_isolate_mix
    deice_full=session.training
    deice_left=deice_full[0].area
    deice_first=[deice_part for deice_part in deice_full if deice_part.area==deice_left]
    deice_rest=[deice_part for deice_part in deice_full if deice_part.area!=deice_left]
    assert deice_isolate_mix(deice_first,deice_rest)['balance']>0.999
    assert deice_isolate_mix(deice_first,deice_first)['balance']==0.
    assert deice_isolate_mix(deice_first,[])['focus'] is None


def test_reason_counters_match_ood_gate(session):
    from glycol_watch.tow_drift.service import deice_paired_historical_reasons
    live=tuple(session.live_signals.values())
    values=deice_paired_historical_reasons(live,session.geometry,session.training)
    expected=session.shift.abnormal
    assert values['items']==len(live) and values['review']==expected
    assert values['furthest']>1
    assert sum(values['reasons'].values())>=expected


def _signal(area, reference, glycol, icing=7., holdover=30., volume=43.):
    return deice_signal_row(type('Ticket', (), {
        'reference': reference, 'area': area, 'readings': (glycol, icing, holdover, volume),
        'outcome': None, 'censored': False})())


def _by_area(verdicts):
    return {verdict.area: verdict for verdict in verdicts}


def _stable_area(area, n=10, glycol=30., start=0, jitter=.15):
    # 确定性小抖动，保证分桶不退化且所有读数集中在同一区间
    return [_signal(area, f'{area}-S-{start+i}', glycol + ((i % 5) - 2) * jitter) for i in range(n)]


def test_small_samples_are_inconclusive_not_drift():
    # 区内只有少量样本时，哪怕读数明显偏离，也只标记证据不足，不把波动报成漂移
    area = deice_AREA_NAMES[0]
    reference = _stable_area(area, n=10, glycol=30.)
    present = [_signal(area, 'tiny-1', 41.), _signal(area, 'tiny-2', 41.5)]
    verdict = _by_area(deice_area_drift_verdicts(reference, present))[area]
    assert verdict.state == 'INSUFFICIENT_EVIDENCE'
    assert verdict.alerts == ()
    index = deice_shift_alert_index(deice_area_drift_verdicts(reference, present))
    assert area not in index['shifted_areas']


def test_share_change_without_within_area_move_is_not_area_anomaly():
    # 分区占比变化只引起样本分布（结构）漂移；区内读数没变就不报区内异常
    north, south = deice_AREA_NAMES[:2]
    reference = _stable_area(north, n=10, glycol=30.) + _stable_area(south, n=10, glycol=30., start=100)
    # 当班北坪占比从 50% 升到 90%，两区读数仍在 30 附近
    present = _stable_area(north, n=18, glycol=30., start=200) + _stable_area(south, n=2, glycol=30., start=300)
    verdicts = _by_area(deice_area_drift_verdicts(reference, present))
    assert verdicts[north].composition_only and verdicts[north].state == 'STABLE'
    assert verdicts[south].state == 'INSUFFICIENT_EVIDENCE'
    index = deice_shift_alert_index(tuple(verdicts.values()))
    assert index['shifted_areas'] == ()
    assert north in index['composition_only_areas']


def _spread_area(area, glycols, start):
    return [_signal(area, f'{area}-SP-{start+i}', glycol) for i, glycol in enumerate(glycols)]


def test_opposite_area_drifts_surface_even_when_pooled_looks_normal():
    # 两区各自明显漂移且方向相反，合并分布看似与基线一致，也要报出受影响分区
    from glycol_watch.tow_drift.buckets import deice_column_shift
    north, south = deice_AREA_NAMES[:2]
    spread = [21. + i * 1. for i in range(20)]  # 21..40 覆盖整个训练区间
    # 基线：两区各拿同一跨度的一半，合并后覆盖全区间
    reference = _spread_area(north, spread[::2], 0) + _spread_area(south, spread[1::2], 100)
    # 当班：北坪整体走低、南坪整体走高，合并后的取值集合仍与基线一致
    present = _spread_area(north, spread[:10], 200) + _spread_area(south, spread[10:], 300)
    pooled = deice_column_shift('glycol', [r.number[0] for r in reference], [r.number[0] for r in present])
    assert pooled.divergence < .05  # 合并视图互相抵消
    verdicts = _by_area(deice_area_drift_verdicts(reference, present))
    assert verdicts[north].state == 'SHIFTED' and verdicts[south].state == 'SHIFTED'
    index = deice_shift_alert_index(tuple(verdicts.values()))
    assert set(index['shifted_areas']) == {north, south}
    assert all(any(alert['feature'] == 'glycol' for alert in verdicts[a].alerts) for a in (north, south))


def test_area_without_history_is_unknown_evidence():
    # 没有历史样本的分区无法比较，标记证据不足，不臆造漂移
    fresh = deice_AREA_NAMES[2]
    reference = _stable_area(deice_AREA_NAMES[0], n=10, glycol=30.)
    present = _stable_area(fresh, n=10, glycol=41., start=400)
    verdict = _by_area(deice_area_drift_verdicts(reference, present))[fresh]
    assert verdict.state == 'AREA_WITHOUT_HISTORY'
    assert verdict.alerts == ()
    assert fresh not in deice_shift_alert_index(deice_area_drift_verdicts(reference, present))['shifted_areas']


def test_missing_current_batch_leaves_area_unjudged():
    area = deice_AREA_NAMES[0]
    reference = _stable_area(area, n=10, glycol=30.)
    verdict = _by_area(deice_area_drift_verdicts(reference, []))[area]
    assert verdict.state == 'NO_CURRENT_SAMPLE' and verdict.alerts == ()


def test_verdict_states_are_closed_vocabulary(session):
    verdicts = deice_area_drift_verdicts(session.training, tuple(session.live_signals.values()))
    assert len(verdicts) == len(deice_AREA_NAMES)
    assert all(verdict.state in deice_VERDICT_STATES for verdict in verdicts)
    # 分区计数与占比自洽
    live_total = len(session.live_signals)
    base_total = len(session.training)
    for verdict in verdicts:
        assert math.isclose(verdict.share_now, verdict.current_count / max(1, live_total), abs_tol=1e-4)
        assert math.isclose(verdict.share_before, verdict.baseline_count / max(1, base_total), abs_tol=1e-4)


def _record(reference, area, glycol, happened, received, revision=1):
    return deice_Record(reference, area, happened, received, revision, None, None,
                        (glycol, 7., 30., 43.), row=0)


def test_late_records_excluded_until_received_then_recomputed_on_revision():
    area = deice_AREA_NAMES[0]
    other = deice_AREA_NAMES[1]
    cutoff = datetime(2025, 12, 28, tzinfo=timezone.utc)
    reference = _stable_area(area, n=10, glycol=30.) + _stable_area(other, n=10, glycol=30., start=100)
    arrived = [_record(f'LIVE-{i}', area, 30. + (i % 3 - 1) * .1, cutoff, cutoff) for i in range(7)]
    # 晚到记录：发生在收件前但收件晚于判定时点，收件前不参与判断
    late = _record('LATE-1', area, 41., cutoff, cutoff.replace(day=29))
    before = deice_area_drift_verdicts(reference, [deice_signal_row(row) for row in arrived])
    assert _by_area(before)[area].state == 'INSUFFICIENT_EVIDENCE'  # 7 < 最小样本量 8
    # 收件后修订改变读数，用新读数重算该区结论
    revised = _record('LATE-1', area, 19., cutoff, cutoff.replace(day=29), revision=2)
    present = [deice_signal_row(row) for row in arrived] + [deice_signal_row(revised)]
    assert len(present) == 8
    after = deice_area_drift_verdicts(reference, present)
    assert _by_area(after)[area].state == 'SHIFTED'  # 收件后 8 条样本，极端读数触发漂移
    assert deice_signal_row(late) not in present  # 旧读数不再进入判断输入


def test_observable_alerts_follow_verdicts_and_validate_thresholds(session):
    incoming = tuple(session.live_signals.values())
    index = deice_observable_shift_alerts(incoming, session.training)
    verdicts = _by_area(deice_area_drift_verdicts(session.training, incoming))
    assert set(index['shifted_areas']) == {a for a, v in verdicts.items() if v.state == 'SHIFTED'}
    for row in index['areas']:
        if row['state'] == 'SHIFTED':
            assert row['alerts'] and all(alert['psi'] >= .25 for alert in row['alerts'])
    import pytest
    with pytest.raises(ValueError):
        deice_area_drift_verdicts(session.training, incoming, min_samples=0)
    with pytest.raises(ValueError):
        deice_area_drift_verdicts(session.training, incoming, psi_threshold=0)
    with pytest.raises(ValueError):
        deice_area_drift_verdicts(session.training, incoming, share_tolerance=0)


def test_diagnostics_expose_area_verdicts(session):
    # 复用会话级数据，确认工作台诊断按分区结论更新当班漂移警报
    payload = {verdict['area']: verdict for verdict in session.shift.public()['areas']}
    assert payload  # 既有全局报告保持不变
    verdicts = {v.area: v for v in session.area_verdicts}
    assert set(verdicts) == set(deice_AREA_NAMES)
    index = deice_shift_alert_index(session.area_verdicts)
    assert all(verdicts[a].state == 'SHIFTED' for a in index['shifted_areas'])
    assert all(verdicts[a].composition_only for a in index['composition_only_areas'])
