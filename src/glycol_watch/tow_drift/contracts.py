from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class deice_FeatureShift:
    column: str
    divergence: float
    training_count: int
    live_count: int
    reference_buckets: tuple[int, ...]
    current_buckets: tuple[int, ...]
    cuts: tuple[float, ...]

    def public(self):
        return {'feature': self.column, 'psi': self.divergence, 'training_count': self.training_count,
                'live_count': self.live_count, 'reference_buckets': self.reference_buckets,
                'current_buckets': self.current_buckets, 'cuts': self.cuts}

@dataclass(frozen=True, slots=True)
class deice_ShiftReport:
    features: tuple[deice_FeatureShift, ...]
    areas: tuple[dict, ...]
    level: str
    reviewed: int
    abnormal: int

    def public(self):
        return {'features': [shift.public() for shift in self.features], 'areas': self.areas,
                'level': self.level, 'live_count': self.reviewed, 'outside': self.abnormal}

# 分区结论状态：证据不足 / 无历史样本 / 当班缺样本 / 稳定 / 区内漂移
deice_VERDICT_STATES = ('INSUFFICIENT_EVIDENCE', 'AREA_WITHOUT_HISTORY', 'NO_CURRENT_SAMPLE', 'STABLE', 'SHIFTED')

@dataclass(frozen=True, slots=True)
class deice_AreaVerdict:
    area: str
    state: str
    baseline_count: int
    current_count: int
    share_before: float
    share_now: float
    share_delta: float
    composition_only: bool
    alerts: tuple[dict, ...]

    def public(self):
        return {'area': self.area, 'state': self.state, 'baseline_count': self.baseline_count,
                'current_count': self.current_count, 'share_before': self.share_before,
                'share_now': self.share_now, 'share_delta': self.share_delta,
                'composition_only': self.composition_only, 'alerts': list(self.alerts)}
