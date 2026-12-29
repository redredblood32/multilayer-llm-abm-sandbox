"""Portable regression gates for verified revisions and shared projections."""
import copy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from dashboard import data
from dashboard.emergence import loader, cohorts, flow

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures/readiness_artifact.json'
ENGINE_AVAILABLE = (Path(__file__).resolve().parents[2] / 'Reflection_engine_main/dataset_measurement.py').is_file()


def json_text(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def canonical_measurement():
    m = json.loads(FIXTURE.read_text())['measurement']
    m.update(schema='reflection_measurement', table_schema='reflection_symbolic_tables')
    for group in ('tables', 'provenance'):
        for rows in m[group].values():
            for row in rows:
                row['table_schema'] = 'reflection_symbolic_tables'
    for name in ('answer_ledger_table', 'direct_carryover_table', 'simulation_tool_call_table',
                 'harness_trace_table', 'docking_protocol_table'):
        m['provenance'].setdefault(name, [])
    m['measurement_sha256'] = hashlib.sha256(json_text(m).encode()).hexdigest()
    return m


def sqlite_measurement(path, measurement):
    """Produce the actual engine read format, including its independent hash."""
    header = {k: v for k, v in measurement.items() if k not in {'tables', 'provenance', 'observations', 'identity_catalogues', 'measurement_sha256'}}
    header['schema'] = 'reflection_measurement_dataset.v1'
    metadata = dict(measurement=header, identity_catalogues=measurement.get('identity_catalogues', {}),
                    table_names=list(measurement['tables']), provenance_names=list(measurement['provenance']))
    rows = {'observations': measurement['observations'], **measurement['tables'], **measurement['provenance']}
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('CREATE TABLE metadata(name TEXT PRIMARY KEY,payload TEXT); CREATE TABLE rows(kind TEXT,item_key TEXT,ordinal INTEGER PRIMARY KEY,payload TEXT);')
        for name, value in metadata.items():
            db.execute('INSERT INTO metadata VALUES(?,?)', (name, json_text(value)))
        for kind, records in rows.items():
            for n, row in enumerate(records):
                db.execute('INSERT INTO rows(kind,item_key,payload) VALUES(?,?,?)', (kind, str(n), json_text(row)))
        digest = hashlib.sha256()
        for name in ('measurement', 'identity_catalogues', 'table_names', 'provenance_names'):
            digest.update(json_text([name, metadata[name]]).encode())
        for kind, key, payload in db.execute('SELECT kind,item_key,payload FROM rows ORDER BY kind,item_key'):
            digest.update(json_text([kind, key, payload]).encode())
        sha = digest.hexdigest()
        db.execute('INSERT INTO metadata VALUES(?,?)', ('measurement_sha256', json_text(sha)))
    return dict(schema='reflection_measurement_dataset.v1', dataset_path=str(path), measurement_sha256=sha)


class MeasurementAccess(unittest.TestCase):
    def setUp(self):
        self.artifact = json.loads(FIXTURE.read_text())
        data.clear()

    def test_shared_snapshot_keeps_typed_agents_and_profile_status(self):
        saved = loader.snapshot(self.artifact)
        run, inputs = loader.from_snapshot(saved), cohorts.from_snapshot(saved)
        self.assertEqual(run.revision, inputs.revision)
        self.assertEqual(len(run.agents), 5)
        self.assertEqual(run.agents, inputs.agents)
        self.assertEqual(run.observations['r5']['semantic_status'], 'semantic_failure')
        self.assertTrue(run.observations['r6']['status_available'])
        self.assertEqual(inputs.profile_status['r6'], 'frozen')
        self.assertNotIn('r6', inputs.present)

    def test_historical_missing_status_stays_unknown(self):
        del self.artifact['measurement']['tables']['observation_profile_table']
        run = loader.load(self.artifact)
        self.assertFalse(run.observations['r6']['status_available'])
        self.assertIsNone(run.observations['r6']['semantic_status'])

    def test_historical_identity_digest_and_invalid_context_are_explicit(self):
        saved = loader.snapshot(self.artifact)
        self.assertEqual(saved.reference['legacy_artifact_sha256'], loader._digest(self.artifact['measurement']))
        self.artifact['measurement']['observations'][0]['context'] = 'damaged'
        with self.assertRaisesRegex(loader.IdentityError, 'context must be an object'):
            loader.snapshot(self.artifact)

    def test_duplicate_observations_rejected_by_both_projections(self):
        self.artifact['measurement']['observations'].append(copy.deepcopy(self.artifact['measurement']['observations'][0]))
        for load in (loader.load, cohorts.load):
            with self.assertRaises(loader.IdentityError):
                load(self.artifact)

    def test_empty_type_catalogue_is_typed_error(self):
        self.artifact['measurement']['agent_types'] = []
        with self.assertRaisesRegex(loader.IdentityError, 'no agent types'):
            loader.snapshot(self.artifact)

    def test_unknown_inner_schema_and_hash_rejected(self):
        self.artifact['measurement'].update(schema='unrecognised.v9', measurement_sha256='bad')
        with self.assertRaises(loader.DataError):
            loader.snapshot(self.artifact)
        del self.artifact['measurement']['schema']
        with self.assertRaisesRegex(loader.IdentityError, 'hash'):
            loader.snapshot(self.artifact)

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_canonical_memory_hash_is_verified_by_engine(self):
        m = canonical_measurement()
        self.assertEqual(len(loader.load(m).observations), 7)
        m['observations'][0]['surfaced_response'] = 'tampered'
        with self.assertRaisesRegex(loader.DataError, 'hash'):
            loader.load(m)

    def test_type_scoped_joins_reject_cross_type_theme(self):
        row = self.artifact['measurement']['tables']['low_to_high_mapping_table'][0]
        row['highlevel_id'] = 'other-only'
        with self.assertRaises(loader.IdentityError):
            loader.snapshot(self.artifact)

    def test_mapping_signal_must_belong_to_same_observation(self):
        row = self.artifact['measurement']['tables']['low_level_signal_table'][0]
        row['observation_id'] = 'r1'
        with self.assertRaises(loader.IdentityError):
            loader.snapshot(self.artifact)

    def test_bad_chain_position_only_disables_chain_projection(self):
        self.artifact['measurement']['provenance']['chain_step_table'][0]['chain_position'] = 'broken'
        saved = loader.snapshot(self.artifact)
        run, inputs = loader.from_snapshot(saved), cohorts.from_snapshot(saved)
        self.assertTrue(run.mentions)
        self.assertEqual(len(inputs.answers), 7)
        self.assertEqual(inputs.chains, {})
        self.assertIn('chains', inputs.projection_errors)

    def test_missing_optional_label_detail_keeps_decisions_available(self):
        del self.artifact['measurement']['tables']['low_to_high_mapping_table'][0]['low_level_label']
        saved = loader.snapshot(self.artifact)
        run, inputs = loader.from_snapshot(saved), cohorts.from_snapshot(saved)
        self.assertEqual(run.mentions, [])
        self.assertEqual(len(inputs.answers), 7)
        self.assertIn('labels', run.projection_errors)

    def test_missing_chain_keeps_partial_recorded_stages(self):
        chain = self.artifact['measurement']['provenance']['chain_step_table']
        self.artifact['measurement']['provenance']['chain_step_table'] = chain[:1]
        inputs = cohorts.load(self.artifact)
        self.assertEqual(sum(map(len, inputs.chains.values())), 1)
        self.assertFalse(inputs.projection_errors)

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_json_and_engine_sqlite_have_equivalent_projections(self):
        m = canonical_measurement()
        memory = loader.snapshot(m)
        with tempfile.TemporaryDirectory() as tmp:
            ref = sqlite_measurement(Path(tmp) / 'measurement.sqlite3', m)
            saved = loader.snapshot(ref)
            a, b = loader.from_snapshot(memory), loader.from_snapshot(saved)
            x, y = cohorts.from_snapshot(memory), cohorts.from_snapshot(saved)
            self.assertEqual(a.observations, b.observations)
            self.assertEqual(a.mentions, b.mentions)
            self.assertEqual(x.answers, y.answers)
            self.assertEqual(x.profile_status, y.profile_status)
            self.assertEqual(x.chains, y.chains)
            self.assertEqual(x.present, y.present)
            self.assertEqual(saved.reference['measurement_sha256'], ref['measurement_sha256'])
            ref['measurement_sha256'] = 'wrong'
            with self.assertRaises(loader.DataError):
                loader.snapshot(ref)

    @unittest.skipUnless(ENGINE_AVAILABLE, 'Optional production engine adapter is absent')
    def test_type_picker_bounds_projection_without_losing_evidence_or_peers(self):
        m = canonical_measurement()
        other = dict(m['observations'][0], observation_id='outside', agent_type_id='other',
                     agent_id='outside-peer', surfaced_response='x' * 40000)
        m['observations'].append(other)
        for row in m['provenance']['evidence_catalog_table']:
            row.pop('agent_type_id', None)
        m['provenance']['evidence_catalog_table'].append(dict(
            evidence_ref_id='outside-ref', answer_unit_id='outside', source_type='profile_fact',
            canonical_reflection_text='Role: ' + 'y' * 40000))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'measurement.sqlite3'
            ref = sqlite_measurement(path, m)
            base, types = loader.dataset_menu(ref)
            self.assertEqual((base, types), loader.dataset_menu(path))
            full, inputs, _ = data._project(loader.snapshot(ref))
            sig = base + ('agent-type', 'type')
            with patch.object(loader, 'MAX_SNAPSHOT_BYTES', 32000):
                with self.assertRaisesRegex(loader.DataError, 'budget'):
                    loader.snapshot(ref)
                run, scoped = data.read(sig), data.inputs_for(sig)
                self.assertEqual(run.agents, full.agents)
                self.assertEqual(scoped.agents, inputs.agents)
                self.assertEqual(run.mentions, full.mentions)
                self.assertEqual(scoped.chains, inputs.chains)
                self.assertEqual(len(scoped.answers), 7)
                self.assertNotIn('outside', scoped.answers)
                with self.assertRaisesRegex(loader.DataError, 'budget'):
                    data.read(base + ('agent-type', 'other'))
            self.assertEqual(list(data.inputs_for(base + ('agent-type', 'other')).answers), ['outside'])
            with self.assertRaises(loader.IdentityError):
                loader.dataset_menu(dict(ref, measurement_sha256='wrong'))
            with self.assertRaises(loader.IdentityError):
                data.read(base + ('agent-type', 'unknown'))
            Path(str(path) + '-wal').write_bytes(b'new commits')
            with self.assertRaises(loader.SnapshotChangedError):
                data.read(sig)

    def test_warm_cache_still_rejects_changed_file_and_wal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'artifact.json'
            path.write_text(json_text(self.artifact))
            signature = loader.stamp(path)
            run = data.read(signature)
            inputs = data.inputs_for(signature)
            self.assertEqual(run.revision, inputs.revision)
            path.write_text(json_text(self.artifact) + ' ')
            with self.assertRaises(loader.SnapshotChangedError):
                data.inputs_for(signature)
            if not ENGINE_AVAILABLE:
                return  # File-cache gate is portable; engine-WAL integration is optional.
            dbpath = Path(tmp) / 'measurement.sqlite3'
            sqlite_measurement(dbpath, canonical_measurement())
            signature = loader.stamp(dbpath)
            data.read(signature)
            wal = Path(str(dbpath) + '-wal')
            wal.write_bytes(b'')
            self.assertEqual(loader.stamp(dbpath), signature)
            wal.write_bytes(b'new commits')
            with self.assertRaises(loader.SnapshotChangedError):
                data.read(signature)

    def test_shared_bundle_opens_one_snapshot_and_cache_is_byte_bounded(self):
        signature = loader.stamp(FIXTURE)
        with patch.object(loader, 'snapshot', wraps=loader.snapshot) as open_snapshot:
            data.read(signature)
            data.inputs_for(signature)
            self.assertEqual(open_snapshot.call_count, 1)
        self.assertLessEqual(data._CACHE_SIZE, data.CACHE_BYTES)
        with patch.object(data, 'CACHE_BYTES', 10):
            data.clear()
            data.read(signature)
            self.assertEqual(data._CACHE_SIZE, 0)

    def test_new_graph_contract_does_not_reuse_a_stale_projection(self):
        signature = loader.stamp(FIXTURE)
        ids = tuple(cohorts.load(FIXTURE).answers)
        old = data.flow_for(signature, 'type', ids, {})
        with patch.object(flow, 'CONTRACT_VERSION', 'next-graph-contract'):
            new = data.flow_for(signature, 'type', ids, {})
        self.assertIsNot(new, old)
        self.assertNotEqual(new['id'], old['id'])


if __name__ == '__main__':
    unittest.main()
