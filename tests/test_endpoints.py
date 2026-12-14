import unittest
import numpy as np
import pandas as pd
from cellshift.endpoints import compound_matches,association

class EndpointTests(unittest.TestCase):
    def test_formatting_matches_but_ambiguous_and_salt_names_do_not(self):
        registry=pd.DataFrame({'DRUG_NAME':['ABT737','X','X','Compound'],'DRUG_ID':[1,2,3,4]})
        result=compound_matches(['ABT-737','X','Compound hydrochloride'],registry).set_index('perturbation')
        self.assertEqual(result.loc['ABT-737','status'],'matched')
        self.assertEqual(result.loc['X','status'],'ambiguous_multiple_ids')
        self.assertEqual(result.loc['Compound hydrochloride','status'],'unmatched')
    def test_cluster_correlation_and_undefined_constant_prediction(self):
        rho,low,high=association([1,2,3,4],[1,2,3,4],['a','a','b','c'],draws=50)
        np.testing.assert_allclose([rho,low,high],1)
        self.assertTrue(np.isnan(association([1,1,1],[1,2,3],['a','b','c'])).all())
