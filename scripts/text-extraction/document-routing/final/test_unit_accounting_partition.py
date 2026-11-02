"""Physical storage-pool partitioning and downstream safety regressions."""
import gzip,hashlib,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from resource_admission import Admission,ResourcePaused,artifact,census,rename
from resource_accounting import measure,pair,unit_usage
from work_units import WorkUnit,write_atomic
from common import write_bytes_secure

class UnitPartitionTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name);self.adm=Admission(self.root)
        self.q=2*os.statvfs(self.root).f_frsize
        self.adm.configure(dict(reserve_bytes_per_document=1,reserve_entries_per_document=1,safety_bytes=0,safety_entries=0,allocation_quantum=self.q))
        self.unit=WorkUnit(self.root,'g0001-u00000');self.doc=dict(document_id=hashlib.sha256(b'one').hexdigest(),sources=[])
        write_atomic(self.unit.folder/'plan.jsonl.gz',gzip.compress((json.dumps(self.doc)+'\n').encode()));self.adm.admit(self.unit)
        self.segments=self.unit.folder/'segments';self.segments.mkdir(exist_ok=True)
    def snapshot(self):return measure(self.adm,self.adm.read_state(),('unit',self.unit.unit_id))
    def test_exact_incident_subtraction_creates_phantom_processing(self):
        # Frozen incident observations are input data, not an external source
        # dependency. The old-code replay is retained in the evidence directory.
        state=self.adm.read_state();state['limits']['allocation_quantum']=8388608
        observed=dict(processing=dict(entries=10,logical_bytes=347762,allocated_bytes=13255168),staging=dict(entries=51,logical_bytes=4261734,allocated_bytes=7347200))
        consistent=dict(processing=dict(entries=9,logical_bytes=347762,allocated_bytes=803328),staging=dict(entries=51,logical_bytes=4261734,allocated_bytes=11410432))
        with patch('resource_accounting.unit_usage',return_value=consistent):
            fixed=measure(self.adm,state,('unit',self.unit.unit_id))
        self.assertEqual(fixed['processing']['allocated_bytes'],9191936)
        self.assertLessEqual(fixed['staging']['allocated_bytes'],28187648)
        self.assertEqual(sum(p['allocated_bytes'] for p in fixed.values()),sum(p['allocated_bytes'] for p in observed.values()))
    def test_each_entry_is_measured_once_and_staging_never_subtracted(self):
        p=self.segments/'seg.parquet';p.write_bytes(b'x'*170000)
        real=Path.stat;calls=[]
        def changing(path,*a,**kw):
            value=real(path,*a,**kw)
            if path==p:
                calls.append(path)
                fields=list(value);fields[6]=170000
                # GPFS-like allocation drift; a second observation would differ.
                class Info:
                    st_mode=value.st_mode;st_size=value.st_size
                    st_blocks=(4194304 if len(calls)==1 else 131072)//512
                return Info()
            return value
        baseline=self.snapshot()['processing']
        with patch.object(Path,'stat',changing):result=self.snapshot()
        self.assertEqual(len(calls),1);self.assertEqual(result['processing'],baseline)
        self.assertGreaterEqual(result['staging']['allocated_bytes'],4194304)
    def test_legitimate_13255168_byte_segment_succeeds(self):
        p=self.segments/'equivalent.parquet'
        with artifact(p,13255168):p.write_bytes(b'x'*13255168)
        self.assertEqual(p.stat().st_size,13255168)
        self.assertEqual(self.adm.read_state()['units'][self.unit.unit_id]['usage'],self.snapshot())
    def test_truly_excessive_output_still_stops(self):
        p=self.segments/'excess.parquet'
        with self.assertRaises(ResourcePaused) as caught:
            with artifact(p,1):p.write_bytes(b'x'*(8*self.q))
        self.assertEqual(caught.exception.detail['reason'],'allocation_allowance_exceeded')
    def test_atomic_replacement_peak_and_reconcile_no_stale_bytes(self):
        p=self.segments/'replace.json';write_bytes_secure(p,b'a'*self.q)
        old=self.snapshot();write_bytes_secure(p,b'b'*(2*self.q));new=self.snapshot()
        self.assertEqual(new['staging']['entries'],old['staging']['entries'])
        self.assertEqual(self.adm.read_state()['units'][self.unit.unit_id]['usage'],new)
        self.assertFalse(list(p.parent.glob('*.partial*')))
    def test_rename_and_retry_do_not_double_charge(self):
        a=self.segments/'old';b=self.segments/'new';write_bytes_secure(a,b'a'*self.q);rename(a,b)
        first=self.snapshot();write_bytes_secure(b,b'a'*self.q)
        self.assertEqual(self.snapshot(),first)
        self.assertEqual(self.adm.read_state()['units'][self.unit.unit_id]['usage'],first)
    def test_reservation_growth_remains_capacity_checked(self):
        self.adm.configure(dict(max_staging_bytes=2*self.q))
        with self.assertRaises(ResourcePaused) as caught:
            with artifact(self.segments/'too-large',10*self.q):self.fail('Unsafe write was admitted')
        self.assertEqual(caught.exception.detail['reason'],'inflight_high_water')
    def test_downstream_scope_and_claim_generation_do_not_share_envelope(self):
        from resource_admission import _local
        tokens=[]
        for _ in range(2):
            with self.adm.claim(self.unit,self.doc,'committing'):
                tokens.append(_local.claims[self.doc['document_id']]);write_bytes_secure(self.segments/'stage.json',b'output')
            self.assertFalse(self.adm.read_state()['active'][self.doc['document_id']].get('claim'))
            self.assertEqual(self.adm.read_state()['units'][self.unit.unit_id]['usage'],self.snapshot())
        self.assertNotEqual(*tokens)

if __name__=='__main__':unittest.main()
