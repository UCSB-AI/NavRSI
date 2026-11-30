import unittest
from experiments.swebench.restore_dependency_images import pin_original_base,equivalent
class RestoreTests(unittest.TestCase):
    def test_original_base_is_pinned_and_ambiguous_evidence_rejected(self):
        digest='a'*64
        result,reference=pin_original_base('FROM --platform=linux/amd64 ubuntu:jammy\n','FROM docker.io/library/ubuntu:jammy@sha256:'+digest)
        self.assertIn('@sha256:'+digest,result)
        with self.assertRaises(ValueError):pin_original_base(result,'missing original evidence')
    def test_compatible_claim_requires_filesystem_and_runtime_config(self):
        old={'RootFS':{'Layers':['same']},'Config':{'Env':['same']},'Architecture':'amd64','Os':'linux','Created':'old'}
        self.assertTrue(equivalent(old,dict(old,Created='new')))
        self.assertFalse(equivalent(old,dict(old,RootFS={'Layers':['different']})))
if __name__=='__main__':unittest.main()
