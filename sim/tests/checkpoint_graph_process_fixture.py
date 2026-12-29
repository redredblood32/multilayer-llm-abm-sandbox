"""Abrupt OS death at publication seams; called only by offline tests."""
from pathlib import Path
import os
import signal
import sys
from simulation_engine.continuation.store import ContinuationStore

root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True);point=sys.argv[2]
with ContinuationStore(root/'store.db',checkpoint_format='chunked_v1') as store:
    store.initialize_lineage('lineage','test')
    if store.owner_session():store.clear_owner_session(evidence={'reason':'verified_test_process_death'})
    store.begin_owner_session({'session_id':point});store.bind_epoch(store.epoch())
    number=1 if point=='setup' else 2
    def kill(where):
        if where==point:os.kill(os.getpid(),137 if os.name == "nt" else signal.SIGKILL)
    store._checkpoint_test_hook=kill
    store.save_snapshot('unit',kind='work_unit',state_payload={'value':number,'run_cursor':{'next':number}},
                        work_unit=None if point=='setup' else {'work_unit_id':'second','dp':1,'tick':1,
                        'step_index':1,'element_type':'agent','element_id':317,'ordinal':2})
    store.end_owner_session(point,reason='finished')
