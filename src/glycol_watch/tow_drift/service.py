from collections import Counter
from math import isfinite
from .contracts import deice_ShiftReport, deice_AreaVerdict
from .buckets import deice_column_shift, deice_fit_breaks, deice_hist_counts, deice_psi
from ..frost_curve.service import deice_FEATURE_NAMES, deice_support_check
from ..profile import deice_AREA_NAMES

__all__ = ('deice_watch', 'deice_largest_contributors', 'deice_conditional_population', 'deice_isolate_mix',
           'deice_window_feedback', 'deice_paired_historical_reasons', 'deice_area_drift_verdicts',
           'deice_shift_alert_index', 'deice_observable_shift_alerts',
           'deice_column_shift', 'deice_fit_breaks', 'deice_hist_counts', 'deice_psi',
           'deice_MIN_AREA_SAMPLES', 'deice_SHARE_TOLERANCE', 'deice_SHIFT_PSI')

# 样本量低于该值时，区内 PSI 只作参考，不下漂移结论，统一标记证据不足
deice_MIN_AREA_SAMPLES = 8
# 分区占比变化超过该绝对值时，提示结构（分区构成）变化，但不据此报区内异常
deice_SHARE_TOLERANCE = .1
deice_SHIFT_PSI = .25


def deice_watch(reference, present, geometry):
    deice_known = {row.area for row in reference}
    deice_outside = Counter(row.area for row in present if not deice_support_check(row, geometry, deice_known).accepted)
    deice_old_areas = Counter(row.area for row in reference)
    deice_new_areas = Counter(row.area for row in present)
    deice_buckets = [deice_column_shift(name, [r.number[i] for r in reference], [r.number[i] for r in present])
               for i, name in enumerate(deice_FEATURE_NAMES)]
    deice_risk = sum(deice_outside.values())
    deice_areas = tuple({'area': name, 'training': deice_old_areas[name], 'current': deice_new_areas[name], 'outside': deice_outside[name],
                   'share_delta': round(deice_new_areas[name]/max(1,len(present))-deice_old_areas[name]/max(1,len(reference)), 5)}
                  for name in deice_AREA_NAMES)
    deice_maximum = max(deice_entry.divergence for deice_entry in deice_buckets)
    if not present:
        deice_level = 'EMPTY'
    elif deice_risk/len(present) > .25:
        deice_level = 'HIGH_OOD'
    elif deice_maximum >= .25:
        deice_level = 'WATCH_SHIFT'
    else:
        deice_level = 'STABLE'
    return deice_ShiftReport(tuple(sorted(deice_buckets,key=lambda row: (-row.divergence, row.column))), deice_areas, deice_level, len(present), deice_risk)


def deice_largest_contributors(report, take=3):
    if take < 1:
        raise ValueError('至少保留一列漂移证据')
    return tuple(deice_feature.public() for deice_feature in report.features[:take])


def deice_conditional_population(report, reference, present):
    # A global mix change can hide a stable process in each work area.
    deice_evidence = []
    for area in deice_AREA_NAMES:
        deice_previous = tuple(row for row in reference if row.area==area)
        current = tuple(row for row in present if row.area==area)
        if not deice_previous or not current:
            deice_evidence.append({'area':area,'state':'NO_PAIR','source':len(deice_previous),'present':len(current),'variables':[]})
            continue
        deice_components = []
        for deice_column, name in enumerate(deice_FEATURE_NAMES):
            source = [row.number[deice_column] for row in deice_previous]
            deice_delivered = [row.number[deice_column] for row in current]
            deice_candidate = deice_column_shift(name,source,deice_delivered)
            deice_overall = next(item for item in report.features if item.column==deice_candidate.column)
            deice_components.append({'feature':name,'conditional_psi':deice_candidate.divergence,
                               'global_psi':deice_overall.divergence,'excess':deice_candidate.divergence-deice_overall.divergence})
        deice_evidence.append({'area':area,'state':'LOW_COUNTS' if min(len(deice_previous),len(current))<8 else 'COMPARABLE',
                         'source':len(deice_previous),'present':len(current),
                         'variables':sorted(deice_components,key=lambda item:(-item['conditional_psi'],item['feature']))})
    return deice_evidence


def deice_isolate_mix(reference,present):
    deice_source_areas = Counter(item.area for item in reference)
    deice_current_areas = Counter(item.area for item in present)
    if not deice_source_areas or not deice_current_areas:
        return {'balance':0.,'focus':None,'rows':[]}
    deice_n_old,deice_n_new = sum(deice_source_areas.values()),sum(deice_current_areas.values())
    deice_entries = []
    for area in deice_AREA_NAMES:
        deice_previous = deice_source_areas[area]/deice_n_old
        current = deice_current_areas[area]/deice_n_new
        deice_entries.append({'area':area,'before':deice_previous,'now':current,'distance':abs(current-deice_previous)})
    deice_dominant = max(deice_entries,key=lambda item:(item['distance'],item['area']))
    return {'balance':sum(item['distance'] for item in deice_entries)/2,'focus':deice_dominant['area'],'rows':deice_entries}


def deice_window_feedback(area, baseline, current, threshold=deice_SHIFT_PSI):
    if threshold<=0 or not isfinite(threshold):
        raise ValueError('漂移报警线须为正有限值')
    baseline = [row for row in baseline if row.area==area]
    current = [row for row in current if row.area==area]
    if not baseline or not current:
        return []
    deice_identified = []
    for deice_column, name in enumerate(deice_FEATURE_NAMES):
        deice_score = deice_column_shift(name,[row.number[deice_column] for row in baseline],[row.number[deice_column] for row in current])
        if deice_score.divergence>=threshold:
            deice_identified.append(deice_score.public())
    return sorted(deice_identified,key=lambda item:(-item['psi'],item['feature']))


def deice_paired_historical_reasons(present,geometry,reference):
    deice_known = {deice_record.area for deice_record in reference}
    deice_suspect = [deice_support_check(deice_record,geometry,deice_known) for deice_record in present]
    counts = Counter(code for deice_finding in deice_suspect for code in deice_finding.reasons)
    return {'items':len(deice_suspect),'review':sum(not deice_finding.accepted for deice_finding in deice_suspect),
            'reasons':dict(counts),'furthest':max((item.novelty for item in deice_suspect),default=0.)}


def deice_area_drift_verdicts(reference, present, min_samples=deice_MIN_AREA_SAMPLES,
                              psi_threshold=deice_SHIFT_PSI, share_tolerance=deice_SHARE_TOLERANCE):
    """按分区下当班读数漂移结论。

    判定只在同一分区内做：分区占比变化只标结构变化，区内读数没变不报区内异常；
    两个分区方向相反的漂移不会在合并视图里互相抵消；样本不足或无历史样本不下漂移结论。
    结论只依据传入样本，晚到记录应在调用前按收件时点过滤，修订后用新读数整体重算。
    """
    if min_samples < 1:
        raise ValueError('分区最小样本量须为正整数')
    if psi_threshold <= 0 or not isfinite(psi_threshold):
        raise ValueError('漂移报警线须为正有限值')
    if share_tolerance <= 0 or not isfinite(share_tolerance):
        raise ValueError('占比变化阈值须为正有限值')
    deice_old_areas = Counter(row.area for row in reference)
    deice_new_areas = Counter(row.area for row in present)
    deice_n_old = max(1, len(reference))
    deice_n_new = max(1, len(present))
    deice_verdicts = []
    for area in deice_AREA_NAMES:
        deice_previous = tuple(row for row in reference if row.area == area)
        current = tuple(row for row in present if row.area == area)
        share_before = deice_old_areas[area] / deice_n_old
        share_now = deice_new_areas[area] / deice_n_new
        share_delta = round(share_now - share_before, 5)
        if not deice_previous:
            # 无历史样本：无基线可比较，标证据不足且不臆造结构或漂移结论
            state, alerts, composition_only = 'AREA_WITHOUT_HISTORY', (), False
        elif not current:
            state, alerts, composition_only = 'NO_CURRENT_SAMPLE', (), False
        elif min(len(deice_previous), len(current)) < min_samples:
            # 样本少时分区波动容易被报成漂移，保留证据但不下漂移结论
            state, alerts = 'INSUFFICIENT_EVIDENCE', ()
            composition_only = abs(share_delta) >= share_tolerance
        else:
            alerts = tuple(deice_window_feedback(area, deice_previous, current, psi_threshold))
            state = 'SHIFTED' if alerts else 'STABLE'
            composition_only = abs(share_delta) >= share_tolerance
        deice_verdicts.append(deice_AreaVerdict(
            area, state, len(deice_previous), len(current), round(share_before, 5), round(share_now, 5),
            share_delta, composition_only, alerts))
    return tuple(deice_verdicts)


def deice_shift_alert_index(verdicts):
    """按分区结论汇总当班漂移警报：只收区内漂移，结构变化单列不冒充区内异常。"""
    deice_alerts = [{'area': verdict.area, 'state': verdict.state,
                     'composition_only': verdict.composition_only, 'alerts': list(verdict.alerts)}
                    for verdict in verdicts if verdict.state == 'SHIFTED' or verdict.composition_only]
    shifted = tuple(item['area'] for item in deice_alerts if item['state'] == 'SHIFTED')
    composition = tuple(item['area'] for item in deice_alerts if item['composition_only'])
    return {'shifted_areas': shifted, 'composition_only_areas': composition, 'areas': deice_alerts}


def deice_observable_shift_alerts(present, reference, geometry=None, min_samples=deice_MIN_AREA_SAMPLES,
                                  psi_threshold=deice_SHIFT_PSI, share_tolerance=deice_SHARE_TOLERANCE):
    deice_verdicts = deice_area_drift_verdicts(reference, present, min_samples, psi_threshold, share_tolerance)
    return deice_shift_alert_index(deice_verdicts)
