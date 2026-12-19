import unittest
import numpy as np
from data304.ranking import rank_scores, rrf, zscore, v9_predict
from data304.features import v5_extract, make_ce_features_v6, make_v7_features


class SyntheticTests(unittest.TestCase):
    def test_stable_ranking(self):
        ids = np.array([[4,7,1]])
        scores = np.array([[.2,.4,.4]])
        np.testing.assert_array_equal(rank_scores(ids,scores), [[7,1,4]])

    def test_fusion(self):
        a = np.arange(200)[None,:]
        b = np.arange(100)[None,::-1]
        np.testing.assert_array_equal(rrf(a,b,30,0),a)
        self.assertEqual(len(np.unique(rrf(a,b,30,.3))),200)

    def test_normalization(self):
        a = np.array([[1.,2.,3.],[4.,4.,4.]])
        s = zscore(a)
        np.testing.assert_allclose(s.mean(axis=1),[0,0])
        np.testing.assert_allclose(s[1],0)

    def test_ce_dimensions(self):
        b = np.linspace(-2,2,100,dtype=np.float32)[None,:]
        self.assertEqual(make_ce_features_v6(b[0]).shape,(100,15))
        X,names = make_v7_features(np.zeros((100,171),np.float32),b,-b)
        self.assertEqual(X.shape,(100,203))
        self.assertEqual(len(names),32)
        self.assertTrue(np.isfinite(X).all())

    def test_attribute_extraction(self):
        a = v5_extract("128 GB 2.50 kg test A1234")
        self.assertIn(("128","gb"),a["units"])
        self.assertIn(("2.5","kg"),a["units"])

    def test_fold_average(self):
        class Model:
            def predict(self, X, num_threads):
                return np.arange(len(X),dtype=float)
        a = v9_predict([Model(),Model(),Model()],np.zeros((200,203)),2)
        self.assertEqual(a.shape,(2,100))
        np.testing.assert_allclose(a[0],a[1])


if __name__ == "__main__":
    unittest.main()
