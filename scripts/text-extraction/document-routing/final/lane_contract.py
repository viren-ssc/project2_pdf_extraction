"""Opaque lane identity and optional, independently validated placement hint."""
import json
import os
import re
from execution_safety import PipelineContractError


class LaneContractError(PipelineContractError):
    def __init__(self, value, source, env):
        self.detail = dict(failure_category='PIPELINE_BUG', reason='invalid_numeric_lane_hint',
            lane_identity=env.get('OCR_LANE_ID'), provided_lane_hint=value, hint_source=source,
            expected_contract='optional nonnegative integer placement hint; OCR_LANE_ID is opaque',
            lane_generation=env.get('OCR_LANE_GENERATION'), job_id=env.get('SLURM_JOB_ID'),
            controller=env.get('OCR_CONTROLLER'))
        super().__init__(json.dumps(self.detail, sort_keys=True))


def numeric_lane_hint(value=None, env=None):
    """Preserve API/legacy/Slurm precedence; never derive a hint from identity.

    Empty environment values mean unset (Slurm --export can clear inheritance).
    Zero is the historical safe default, not an identity-to-number mapping.
    """
    env = os.environ if env is None else env
    source = 'lane_hint API'
    if value is None:
        source, value = next(((key, env[key]) for key in
            ('OCR_LANE_HINT', 'S1_CPU_LANE_HINT', 'SLURM_ARRAY_TASK_ID', 'SLURM_PROCID')
            if env.get(key) not in (None, '')), ('default', 0))
    if isinstance(value, bool) or not (type(value) is int or
            isinstance(value, str) and re.fullmatch(r'[+]?[0-9]+', value.strip())):
        raise LaneContractError(value, source, env)
    result = int(value)
    if result < 0:
        raise LaneContractError(value, source, env)
    return result
