"""Lane-local warning, bounded healthy scale-out, and systemic risk boundaries."""
import copy,hashlib,unittest
from pathlib import Path
from elastic_capacity import Config,Policy
from fleet_memory import evaluate
from memory_guard import Config as MemoryConfig,Policy as MemoryPolicy,WARNING,NORMAL,HARD
from test_elastic_capacity import state,observation

class FleetMemoryTests(unittest.TestCase):
    def fixture(self,lanes=10,warnings=1):
        c=Config();s=state(c,lanes=lanes,active=lanes)
        for l in s['lanes'].values():l['first_running_at']=-1000
        p=Policy(s,c)
        return c,s,p

    def obs(self,now,lanes=10,warnings=1,current=90_000_000_000):
        o=observation(now,lanes=lanes)
        for k in o['models']:o['models'][k]['finals']=0
        for index,(name,j) in enumerate(o['jobs'].items()):
            j['progress']=dict(last_productive=now,oldest_claim=now,inflight=1)
            j['inflight']=1
            j['memory'].update(node_available=100_000_000_000)
            if index<warnings:j['memory'].update(state=WARNING,current=current)
        return o

    def replay(self,warnings=1,lanes=10,stop=350):
        c,s,p=self.fixture(lanes,warnings);actions=[]
        for now in range(100,stop+1,5):actions+=p.step(self.obs(now,lanes,warnings),now)
        return c,s,p,actions

    def test_single_warning_does_not_block_healthy_scale_out(self):
        c,s,p,a=self.replay(1)
        self.assertFalse(s['fleet_memory']['systemic'])
        self.assertEqual(s['memory_throttled_lanes'],1)
        self.assertEqual(next(iter(s['lanes'].values()))['status'],'MEMORY_THROTTLED')
        self.assertTrue(any(x['action']=='allocate_cpu' for x in a))
        self.assertTrue(all(x['count']<=c.lane_batch for x in a if x['action']=='allocate_cpu'))

    def test_four_warning_lanes_with_six_productive_allow_scale_out(self):
        c,s,p,a=self.replay(4)
        self.assertFalse(s['fleet_memory']['systemic']);self.assertEqual(s['effective_supply'],6)
        self.assertGreater(s['healthy_capacity_deficit'],0)
        self.assertTrue(any(x['action']=='allocate_cpu' for x in a))
        self.assertEqual(sum(l['status']=='MEMORY_THROTTLED' for l in s['lanes'].values()),4)

    def test_warning_count_alone_is_not_systemic(self):
        c,s,p,a=self.replay(6)
        self.assertFalse(s['fleet_memory']['systemic'])
        self.assertTrue(any(x['action']=='allocate_cpu' for x in a))

    def test_widespread_near_hard_blocks_expansion(self):
        c,s,p=self.fixture();a=[]
        for now in range(100,351,5):a+=p.step(self.obs(now,warnings=8,current=101_000_000_000),now)
        self.assertTrue(s['fleet_memory']['systemic']);self.assertIn('widespread_near_hard',s['fleet_memory']['reasons'])
        self.assertFalse(any(x['action']=='allocate_cpu' for x in a));self.assertLess(s['active'],10)

    def test_rising_warning_distribution_predicts_hard(self):
        c,s,p=self.fixture()
        p.step(self.obs(100,warnings=6,current=86_000_000_000),100)
        p.step(self.obs(105,warnings=6,current=88_000_000_000),105)
        self.assertIn('widespread_rising_toward_hard',s['fleet_memory']['reasons'])

    def test_strict_majority_boundary_documented(self):
        c,s,p=self.fixture();p.step(self.obs(100,warnings=5,current=100_000_000_000),100)
        self.assertFalse(s['fleet_memory']['systemic'])
        p.step(self.obs(105,warnings=6,current=100_000_000_000),105)
        self.assertTrue(s['fleet_memory']['systemic'])
        self.assertEqual(s['fleet_memory']['strict_majority_threshold'],.5)

    def test_two_independent_new_lanes_warning_early_block_scale_out(self):
        c,s,p=self.fixture()
        names=list(s['lanes'])
        for n in names[:2]:s['lanes'][n]['first_running_at']=95
        p.step(self.obs(100,warnings=2),100)
        self.assertIn('repeated_new_lane_warnings',s['fleet_memory']['reasons'])

    def test_one_early_warning_is_still_local(self):
        c,s,p=self.fixture();next(iter(s['lanes'].values()))['first_running_at']=95
        p.step(self.obs(100,warnings=1),100)
        self.assertFalse(s['fleet_memory']['systemic'])

    def test_hard_and_emergency_protections_unchanged(self):
        c=MemoryConfig();self.assertEqual((c.warning,c.hard,c.emergency,c.warning-c.hysteresis,c.recovery_dwell),(85_000_000_000,109_000_000_000,132_000_000_000,78_000_000_000,5))
        for memory in (109_000_000_000,132_000_000_000):
            p=MemoryPolicy(c);self.assertEqual(p.update(dict(timestamp=100,current=memory,node_available=100_000_000_000),100),HARD)

    def test_warning_recovery_requires_five_continuous_seconds(self):
        p=MemoryPolicy();sample=lambda m,t:dict(timestamp=t,current=m,node_available=100_000_000_000)
        self.assertEqual(p.update(sample(88_000_000_000,100),100),WARNING)
        self.assertEqual(p.update(sample(78_000_000_000,101),101),WARNING)
        self.assertEqual(p.update(sample(79_000_000_000,104),104),WARNING)
        self.assertEqual(p.update(sample(78_000_000_000,105),105),WARNING)
        self.assertEqual(p.update(sample(78_000_000_000,109),109),WARNING)
        self.assertEqual(p.update(sample(78_000_000_000,110),110),NORMAL)

    def test_recovered_lane_rejoins_without_fleet_restart(self):
        c,s,p=self.fixture();p.step(self.obs(100,warnings=1),100)
        for now in range(105,401,5):p.step(self.obs(now,warnings=0),now)
        self.assertEqual(s['memory_throttled_lanes'],0)
        self.assertTrue(all(l['status']=='ACTIVE' for l in s['lanes'].values()))

    def test_allocated_is_not_productive_supply_and_draining_excluded(self):
        c,s,p=self.fixture(lanes=12);names=list(s['lanes'])
        for n in names[-3:]:s['lanes'][n]['status']='DRAINING'
        p.step(self.obs(100,lanes=12,warnings=4),100)
        self.assertEqual(s['allocated'],12);self.assertEqual(s['effective_supply'],5)
        self.assertEqual(s['memory_throttled_lanes'],4);self.assertEqual(s['draining'],3)

    def test_gpu_overload_does_not_add_cpu_to_replace_warning_lanes(self):
        c,s,p=self.fixture();a=[]
        for now in range(100,601,5):
            o=self.obs(now,warnings=4)
            for k in o['models']:o['models'][k].update(queue=10000,oldest_age=1300)
            a+=p.step(o,now)
        self.assertFalse(any(x['action']=='allocate_cpu' for x in a));self.assertEqual(s['active'],1)  # Healthy probe under GPU pressure.

    def test_missing_productivity_prevents_scale_out(self):
        c,s,p=self.fixture();a=[]
        for now in range(100,351,5):
            o=self.obs(now,warnings=1);o['productive_lanes']=0
            for j in o['jobs'].values():j['progress']['last_productive']=None
            a+=p.step(o,now)
        self.assertFalse(any(x['action']=='allocate_cpu' for x in a))

    def test_lock_pressure_stops_scale_out_despite_empty_gpu_queue(self):
        c,s,p=self.fixture();a=[]
        for now in range(100,351,5):
            o=self.obs(now,warnings=1);o['lock_wait_p95']=6;a+=p.step(o,now)
        self.assertFalse(any(x['action']=='allocate_cpu' for x in a))

    def test_storage_floor_stops_scale_out(self):
        c,s,p=self.fixture();o=self.obs(100,warnings=1);o['storage']['free_inodes']=1
        self.assertFalse(any(x['action']=='allocate_cpu' for x in p.step(o,100)));self.assertEqual(s['active'],0)

    def test_unsafe_node_is_global_but_never_ready_lane_is_local(self):
        c,s,p=self.fixture();o=self.obs(100,warnings=1);next(iter(o['jobs'].values()))['memory']['node_available']=1;p.step(o,100)
        self.assertTrue(s['fleet_memory']['systemic'])
        c,s,p=self.fixture();next(iter(s['lanes'].values()))['first_running_at']=100;o=self.obs(100,warnings=1);next(iter(o['jobs'].values()))['memory']['timestamp']=0;p.step(o,100)
        self.assertFalse(s['fleet_memory']['systemic'])
        self.assertEqual(next(iter(s['lanes'].values()))['telemetry_state'],'STARTING_UNREADY')

    def test_total_allocation_and_pending_capacity_bound_fresh_requests(self):
        c,s,p=self.fixture(lanes=24);a=[]
        for now in range(100,351,5):a+=p.step(self.obs(now,lanes=24,warnings=4),now)
        self.assertLessEqual(s['desired_allocated'],24)
        self.assertFalse(any(x['action']=='allocate_cpu' for x in a))
        self.assertLessEqual(s['desired_allocated'],c.max_lanes)

    def test_config_rejects_unsafe_fraction_boundaries(self):
        for fraction in (.1,1,2):
            with self.assertRaises(ValueError):Config(fleet_memory_warning_fraction=fraction)

if __name__=='__main__':unittest.main()
