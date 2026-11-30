import unittest
from experiments.swebench.image_equivalence import apt_versions,compare_versions,recipe_locks,same_recipe_except_base

class EquivalenceTests(unittest.TestCase):
    def test_recipe_requires_full_conda_build_and_pip_versions(self):
        text="\nname: testbed\ndependencies:\n  - python=3.9=build\n  - pip:\n      - numpy==1.2\n      - unpinned\n\nEOF_DEPENDENCY_1\n"
        locks=recipe_locks(text)
        self.assertEqual(locks['conda']['python'],{'version':'3.9','build':'build'})
        self.assertEqual(locks['unlocked_specs'],['unpinned'])
    def test_extra_or_different_versions_fail_closed(self):
        locks={'conda':{'python':{'version':'3.9','build':'build'}},'pip':{'numpy':'1.2'},'unlocked_specs':[]}
        manifest={'conda_testbed':[dict(name='python',version='3.9',build='build')],
            'python_distributions':[dict(name='numpy',version='1.2')], 'dpkg':{'libc6':'1'}}
        self.assertTrue(compare_versions(locks,manifest,{'libc6':'1'})['locked_runtime_dependencies_equivalent'])
        manifest['conda_testbed'].append(dict(name='unknown',version='1',build='x'))
        self.assertFalse(compare_versions(locks,manifest,{'libc6':'1'})['locked_runtime_dependencies_equivalent'])
        manifest['python_distributions'][0]['version']='2'
        self.assertTrue(compare_versions(locks,manifest,{'libc6':'1'})['version_mismatches'])
    def test_recipe_changes_beyond_pinned_base_are_rejected(self):
        old='FROM --platform=linux/amd64 ubuntu:jammy\n\nRUN true\n'
        new='FROM --platform=linux/amd64 ubuntu:jammy@sha256:123\nRUN true\n'
        self.assertTrue(same_recipe_except_base(old,new))
        self.assertFalse(same_recipe_except_base(old,new+'RUN pip install unpinned\n'))
    def test_os_tzdata_is_not_mistaken_for_overwritten_python_distribution(self):
        locks={'conda':{},'pip':{'tzdata':'2023.1'},'unlocked_specs':[]}
        manifest={'conda_testbed':[dict(name='tzdata',version='2025b',build='x',files_count=100,python_distribution_names=[])],
                  'python_distributions':[dict(name='tzdata',version='2023.1')],'dpkg':{'libc6':'1'}}
        self.assertFalse(compare_versions(locks,manifest,{'libc6':'1'})['locked_runtime_dependencies_equivalent'])
    def test_original_apt_setup_parser_retains_epoch_and_architecture(self):
        self.assertEqual(apt_versions('#6 22.5 Setting up libx:amd64 (1:2.3-4) ...'),{'libx:amd64':'1:2.3-4'})
if __name__=='__main__':unittest.main()
