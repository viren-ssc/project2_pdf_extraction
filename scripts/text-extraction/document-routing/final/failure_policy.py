"""Evidence-based CPU failure categories; retry counts remain in the unit journal."""
import errno
from execution_safety import PipelineContractError


class UnsupportedPdfInput(ValueError):
    """Confirmed source-level PDF limitation, not a generated schema fault."""


def classify_failure(error,stage):
    causes=[];objects=[];cursor=error;seen=set()
    while cursor is not None and id(cursor) not in seen and len(causes)<8:
        seen.add(id(cursor));objects.append(cursor);causes.append(f'{type(cursor).__name__}: {cursor}');cursor=cursor.__cause__ or cursor.__context__
    message=causes[0];lower=' | '.join(causes).lower();category='LIBRARY_STAGE_FAILURE';state='resource_failure';route=None
    if any(isinstance(e,PipelineContractError) for e in objects):category='PIPELINE_BUG'
    elif any(isinstance(e,TimeoutError) for e in objects):category='STAGE_TIMEOUT';route='long'
    elif any(isinstance(e,MemoryError) for e in objects) or 'decoded image exceeds' in lower or 'image size' in lower:
        category='RESOURCE_CONTENT_LIMIT';route='long'
    elif any(isinstance(e,OSError) and getattr(e,'errno',None) in (errno.ESTALE,errno.EIO,errno.ETIMEDOUT,errno.ENOSPC,errno.ECONNRESET) for e in objects):
        category='TRANSIENT_INFRASTRUCTURE';state='transient_failure'
    elif any(isinstance(e,UnsupportedPdfInput) for e in objects):
        category='MALFORMED_INPUT';state='invalid_input'
    elif any(type(e).__name__ in ('FzErrorFormat','FileDataError','EmptyFileError') for e in objects) or 'source_hash_mismatch' in lower:
        category='MALFORMED_INPUT';state='invalid_input'
    elif stage=='inspection' and isinstance(error,ValueError):category='PIPELINE_BUG'
    result=dict(state=state,failure_category=category,error=message,cause_chain=causes)
    if route:result['execution_route']=route
    return result
