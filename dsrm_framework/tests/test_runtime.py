"""Independent release smoke tests using only the example's invented readings."""
import unittest
from examples.demo import batch, demo, WINDOW, CONFIG
from offline_contracts import contracts as c, fusion, gates, features


class Runtime(unittest.TestCase):
    def test_order_and_lineage(self):
        out = demo()
        self.assertEqual(out['vector'], (9, 4))
        self.assertEqual(out['names'], ('right:mean', 'left:mean'))
        self.assertEqual(out['content_hash'], c.sealed_content(out))
        self.assertEqual(len(out['lineage']), 3)

    def test_unimodal(self):
        out = fusion.from_batches([batch('left')], WINDOW, dict(CONFIG, modalities=['left']))
        self.assertEqual(out['vector'], (4,))

    def test_missing(self):
        with self.assertRaises(c.ContractError) as err:
            fusion.from_batches([batch('left')], WINDOW, CONFIG)
        self.assertEqual(err.exception.disposition, 'ABSTAIN')

    def test_closed_request(self):
        with self.assertRaises(c.ContractError) as err:
            fusion.from_batches([], WINDOW, dict(CONFIG, extra=True))
        self.assertEqual(err.exception.disposition, 'REJECT')

    def test_immutable(self):
        with self.assertRaises(TypeError):
            batch('left')['time']['units'] = 'ms'

    def test_tamper(self):
        b = c.thaw(batch('left'))
        b['values'][0] += 1
        with self.assertRaises(c.ContractError) as err:
            fusion.from_batches([b, batch('right')], WINDOW, CONFIG)
        self.assertEqual(err.exception.reason, 'HASH_MISMATCH')

    def test_direct_assembly(self):
        blocks = [features.mean(batch(x), WINDOW, dict(CONFIG, modalities=[x], operation='mean'))
                  for x in ('left', 'right')]
        self.assertEqual(fusion.assemble(blocks, WINDOW, CONFIG), demo())

    def test_unknown(self):
        b = c.thaw(batch('left'))
        source = b.pop('source')
        b['claims'].pop()
        source['sha256'] = c.semantic_hash(b)
        b['source'] = source
        with self.assertRaises(c.ContractError) as err:
            fusion.from_batches([b, batch('right')], WINDOW, CONFIG)
        self.assertEqual(err.exception.reason, 'INCOMPLETE_VALIDITY')

    def test_boundary(self):
        self.assertEqual(gates.membership(2, 0, 0, 2), 'excluded')
        self.assertEqual(gates.membership(2, 1, 0, 2), 'ambiguous')

    def test_states(self):
        states = ['unknown', 'invalid', 'observed', 'observed']
        self.assertEqual(gates.roundtrip(states), states)

    def test_integrity(self):
        c.check_global_integrity()
        self.assertEqual(demo()['content_hash'], demo()['content_hash'])


if __name__ == '__main__':
    unittest.main()
