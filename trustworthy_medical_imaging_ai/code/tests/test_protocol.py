"""Focused independent numerical tests; no dataset download or model training."""
import sys
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.special import softmax
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python_modules"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trust_study import (bins, policy, scores, temperature, classification_metrics,
                         dice_iou, surface_distance, lesion_audit, paired_bootstrap,
                         holm, binary_calibrators, risk_curve, finite_quantile,
                         conformal_set, class_nonconformity, set_metrics, interval_calibrate,
                         interval_metrics, uncertainty_components, ood_metrics,
                         reference, validate_reference, phantom_images, lesion_phantom,
                         fidelity, repeatability, evidence_rows, combine_evidence,
                         fixed_logits, validate_prediction_table)
from trust_models import (TinyCNN, group_dro_weights, irm_penalty, probability_draws,
                          integrated_gradients, grad_cam, exact_shapley, occlusion_map,
                          pgd, FixedLogistic)


class TestMetrics(unittest.TestCase):
    def test_confusion_and_absent_label(self):
        p=np.array([[.9,.1],[.8,.2],[.3,.7],[.2,.8]])
        cm,t=classification_metrics(p,np.array([0,1,1,1]))
        np.testing.assert_array_equal(cm,[[1,0],[1,2]])
        self.assertAlmostEqual(t.loc[1,'sensitivity'],2/3)
        self.assertAlmostEqual(t.loc[0,'precision'],.5)
        _,t=classification_metrics(p,np.zeros(4,int))
        self.assertTrue(np.isnan(t.auroc).all())

    def test_segmentation_empty_and_physical_spacing(self):
        a=np.zeros((9,9),bool); b=a.copy(); a[3,3]=1; b[3,4]=1
        self.assertEqual(dice_iou(a,b),(0.,0.))
        self.assertTrue(np.isnan(dice_iou(~np.ones_like(a),~np.ones_like(a))[0]))
        self.assertEqual(surface_distance(a,b,(1.,2.))['hd95'],2.)
        self.assertTrue(np.isnan(surface_distance(a,np.zeros_like(a),(1.,2.))['assd']))

    def test_surface_distance_rejects_unknown_spacing(self):
        mask = np.ones((4, 4), dtype=bool)
        with self.assertRaisesRegex(ValueError, "geometry"):
            surface_distance(mask, mask, (1., np.nan))

    def test_silent_failure(self):
        ref,large,_=lesion_phantom(1)
        self.assertGreater(dice_iou(ref,large)[0],.95)
        self.assertEqual(lesion_audit(ref,large)['lesion_sensitivity'],.5)

    def test_group_bootstrap_and_holm(self):
        ci=paired_bootstrap([1.,1.,1.,-1.],['A','A','A','B'],draws=100)
        self.assertEqual(ci['estimate'],0.)
        self.assertEqual(ci['groups'],2)
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])

    def test_bootstrap_rejects_missing_groups(self):
        with self.assertRaisesRegex(ValueError, "paired"):
            paired_bootstrap([.1, .2], ["A", None])

    def test_reference_rejects_nonbinary_nuisance(self):
        benchmark = reference(sizes=(40,) * 6)
        benchmark["nuisance"][0] = 2
        with self.assertRaisesRegex(ValueError, "nuisance"):
            validate_reference(benchmark)

    def test_reference_group_isolation(self):
        d=reference(sizes=(40,40,40,40,40,40))
        validate_reference(d)
        d['groups'][40]=d['groups'][0]
        with self.assertRaises(ValueError): validate_reference(d)


class TestCalibration(unittest.TestCase):
    def test_empty_review_boundary(self):
        p=np.array([[.75,.25],[.5,.5]])
        report=policy(p,np.array([1,0]),.75)
        self.assertEqual((report['coverage'],report['risk'],report['review']),(.5,1.,1))
        self.assertTrue(np.isnan(policy(p,np.array([1,0]),.9)['risk']))

    def test_temperature_preserves_labels_and_reduces_overconfidence(self):
        z=np.tile([[8.,0.]],(10,1)); y=np.array([0]*7+[1]*3)
        t=temperature(z,y); raw,scaled=softmax(z,axis=1),softmax(z/t,axis=1)
        np.testing.assert_array_equal(raw.argmax(1),scaled.argmax(1))
        self.assertLess(scores(scaled,y)['nll'],scores(raw,y)['nll'])
        self.assertAlmostEqual(scaled[0,0],.7,places=4)
        np.testing.assert_allclose(softmax(z/1.,axis=1),raw)

    def test_probability_one_in_final_bin(self):
        y=np.array([0,1]); p=np.array([[1.,0.],[0.,1.]])
        self.assertEqual(bins(p,y),[(9,2,1.,1.)]); self.assertEqual(scores(p,y)['ece'],0.)

    def test_proper_scores_and_probability_validation(self):
        r=scores(np.array([[.75,.25],[.25,.75]]),np.array([0,0]))
        self.assertAlmostEqual(r['nll'],-np.log(.75*.25)/2)
        self.assertAlmostEqual(r['brier'],.625)
        with self.assertRaises(ValueError): scores(np.array([[.6,.6]]),np.array([0]))

    def test_binary_calibration_mapping(self):
        z=np.column_stack([np.zeros(6),[-3.,-2.,-1.,1.,2.,3.]])
        p,iso=binary_calibrators(z,np.array([0,0,1,0,1,1]))
        np.testing.assert_allclose(p.predict_proba(z[:,1,None]).sum(1),1)
        self.assertTrue(np.all(np.diff(iso.predict(z[:,1]))>=0))
        self.assertTrue(0<=iso.predict([-100.])[0]<=1)

    def test_risk_curve_ties(self):
        p=np.array([[.9,.1],[.1,.9],[.7,.3],[.4,.6]])
        curve,area=risk_curve(p,np.array([0,0,0,1]))
        np.testing.assert_allclose(curve.coverage,[.5,.75,1.])
        np.testing.assert_allclose(curve.risk,[.5,1/3,.25])
        self.assertAlmostEqual(area,.5*.5+.25/3+.25*.25)


class TestConformal(unittest.TestCase):
    def test_prediction_sets_reject_malformed_probabilities_and_labels(self):
        cal = np.array([[.8, .2], [.2, .8]])
        with self.assertRaisesRegex(ValueError, 'Class order/width'):
            conformal_set(cal, [0, 1], [.7, .3])
        with self.assertRaisesRegex(ValueError, 'Invalid set/label alignment'):
            set_metrics([[True, False]], [0.0])
        with self.assertRaisesRegex(ValueError, 'Invalid set/label alignment'):
            set_metrics([[True, False]], 0)
        self.assertEqual(set_metrics([[True, False]], [0])['coverage'], 1.)

    def test_finite_rank_and_ties(self):
        self.assertEqual(finite_quantile([.1,.2,.2,.4],.4),.2)
        self.assertTrue(np.isinf(finite_quantile([.1,.2],.1)))
        cal=np.array([[.8,.2],[.2,.8]]); y=np.array([0,1])
        sets,q,_=conformal_set(cal,y,cal,.1,'raps')
        self.assertTrue(sets.all()); self.assertTrue(np.isinf(q))

    def test_aps_raps_column_order(self):
        p=np.array([[.2,.7,.1],[.5,.5,0.]])
        np.testing.assert_allclose(class_nonconformity(p,'aps'),[[.9,.7,1.],[.5,1.,1.]])
        np.testing.assert_allclose(class_nonconformity(p,'raps',lam=.1,kreg=1),[[1.,.7,1.2],[.5,1.1,1.2]])

    def test_regression_interval(self):
        q,s=interval_calibrate([0,0,0],[1,1,1],[.5,2,-1],.5)
        np.testing.assert_allclose(s,[0,1,1]); self.assertEqual(q,1.)
        self.assertEqual(interval_metrics([-1],[2],[0])['coverage'],1.)
        with self.assertRaises(ValueError): interval_calibrate([2],[1],[1],.5)
        with self.assertRaisesRegex(ValueError, 'Invalid interval bounds'):
            interval_calibrate([-np.inf], [1.], [0.])
        with self.assertRaisesRegex(ValueError, 'finite references and alpha'):
            interval_metrics([0.], [1.], [0.], alpha=0.)
        score = interval_metrics([-np.inf], [np.inf], [0.])
        self.assertEqual(score['coverage'], 1.)
        self.assertTrue(np.isposinf(score['width']) and np.isposinf(score['interval_score']))

    def test_uncertainty_decomposition(self):
        p=np.array([[[1.,0.]],[[0.,1.]]])
        m,h,eh,mi,v=uncertainty_components(p)
        np.testing.assert_allclose(m,[[.5,.5]])
        self.assertAlmostEqual(h[0],np.log(2)); self.assertEqual(eh[0],0.)
        self.assertAlmostEqual(mi[0],np.log(2)); np.testing.assert_allclose(v,[[.25,.25]])


class TestTorchAndCausal(unittest.TestCase):
    def test_forward_backward_and_mc_dropout(self):
        torch.manual_seed(731); model=TinyCNN()
        x=torch.rand(3,1,28,28); z=model(x); z.sum().backward()
        self.assertEqual(tuple(z.shape),(3,2))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        bn=model.conv[1]; mean=bn.running_mean.clone(); var=bn.running_var.clone()
        p=probability_draws(model,x[:,0].numpy(),draws=3,mc_dropout=True)
        self.assertEqual(p.shape,(3,3,2)); np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        torch.testing.assert_close(mean,bn.running_mean); torch.testing.assert_close(var,bn.running_var)
        self.assertTrue(model.training)

    def test_group_dro_irm_gradients(self):
        w=group_dro_weights(torch.tensor([.5,.5]),torch.tensor([1.,3.]))
        self.assertAlmostEqual(float(w.sum()),1.,places=6); self.assertGreater(float(w[1]),float(w[0]))
        logits=torch.tensor([[1.,2.],[3.,1.]],requires_grad=True)
        penalty=irm_penalty(logits,torch.tensor([0,1])); penalty.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_integrated_gradient_known_linear(self):
        m=nn.Sequential(nn.Flatten(),nn.Linear(4,2,bias=False))
        with torch.no_grad(): m[1].weight.copy_(torch.tensor([[1.,2.,3.,4.],[0.,0.,0.,0.]]))
        x=torch.ones(1,1,2,2); ig,res=integrated_gradients(m,x,torch.zeros_like(x),0,steps=8)
        torch.testing.assert_close(ig.flatten(),torch.arange(1.,5.)); torch.testing.assert_close(res,torch.zeros(1))

    def test_gradcam_and_hook_removal(self):
        m=TinyCNN().eval(); layer=m.conv[-1]; before=len(layer._forward_hooks)
        cam=grad_cam(m,layer,torch.rand(1,1,28,28),0)
        self.assertEqual(tuple(cam.shape),(1,1,28,28)); self.assertTrue(torch.isfinite(cam).all())
        self.assertEqual(len(layer._forward_hooks),before)

    def test_shapley_and_occlusion(self):
        x=np.array([[1.,2.]]); b=np.zeros_like(x)
        f=lambda a: a.sum()
        v,d=exact_shapley(f,x,b,[np.array([[True,False]]),np.array([[False,True]])])
        np.testing.assert_allclose(v,[1.,2.]); self.assertEqual(d,3.)
        np.testing.assert_allclose(occlusion_map(f,x,0.,1),x)

    def test_known_scm_and_bounded_perturbation(self):
        y=np.array([0,1]); noise=np.zeros((2,28,28))
        a,m,marker=phantom_images(y,np.zeros(2),noise); b,n,_=phantom_images(y,np.ones(2),noise)
        np.testing.assert_array_equal(m,n); np.testing.assert_array_equal(a[:,~marker],b[:,~marker])
        m=TinyCNN().eval(); x=torch.rand(2,1,28,28)
        out=pgd(m,x,torch.tensor([0,1]),.03,steps=2)
        self.assertLessEqual(float((out-x).abs().max()),.030001)
        self.assertTrue((out>=0).all() and (out<=1).all())

    def test_fixed_logistic_agreement(self):
        d=dict(mean=np.zeros(196),scale=np.ones(196),weight=np.linspace(-1,1,196),intercept=np.array(.3))
        x=np.random.default_rng(1).random((3,28,28)).astype('float32')
        m=FixedLogistic(d); z=m(torch.from_numpy(x[:,None])).detach().numpy()
        np.testing.assert_allclose(z,fixed_logits(x,d),atol=1e-5)


class TestFidelityAndEvidence(unittest.TestCase):
    def test_ood_known_ranking(self):
        r=ood_metrics([.1,.2],[.8,.9],.5)
        self.assertEqual(r['auroc'],1.); self.assertEqual(r['ap'],1.)
        self.assertEqual(r['false_alarm'],0.); self.assertEqual(r['detection'],1.)

    def test_fidelity_identity_and_known_shift(self):
        x=np.zeros((16,16)); x[4:8,4:8]=1
        r=fidelity(x,x); self.assertEqual(r['mse'],0.); self.assertTrue(np.isinf(r['psnr'])); self.assertAlmostEqual(r['ssim'],1.)
        self.assertGreater(fidelity(x,np.zeros_like(x))['mse'],0.)
        a=np.array([1.,2.,3.]); r=repeatability(a,a)
        self.assertEqual(r['mdc95'],0.); self.assertAlmostEqual(r['icc_a1'],1.)
        self.assertEqual(repeatability(a,a+1)['bias'],1.)

    def test_explicit_prediction_interface(self):
        t=pd.DataFrame(dict(ids=['a','b'],group=['A','B'],role=['train','test'],
              target=['negative','positive'],p_0=[.8,.1],p_1=[.2,.9],
              dataset='toy',model_revision='r1',target_definition='binary target',
              independent_unit='subject',reference_definition='known label'))
        args=dict(class_order=['negative','positive'],dataset='toy',model_revision='r1',
                  target_definition='binary target',independent_unit='subject',
                  reference_definition='known label')
        checked,mapping=validate_prediction_table(t,**args)
        self.assertEqual(mapping['positive'],1); self.assertEqual(len(checked),2)
        t.loc[1,'group']='A'
        with self.assertRaises(ValueError): validate_prediction_table(t,**args)

    def test_missing_and_incompatible_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            t=combine_evidence(folder,'r1'); self.assertTrue(t.status.eq('pending').all())
            row=evidence_rows(pd.DataFrame([{'accuracy':.5}]),task='toy',metric='accuracy',dataset='toy',reference='known',revision='r1',stage=1,unit='group',direction='higher',limitation='test fixture')
            path=Path(folder)/'01_evidence.csv'; row.to_csv(path,index=False)
            self.assertEqual(combine_evidence(folder,'r1').iloc[0].status,'observed_synthetic')
            self.assertEqual(combine_evidence(folder,'r2').iloc[0].status,'review_required')
            row.assign(value=np.inf).to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError, 'Evidence status'):
                combine_evidence(folder,'r1')
            row.assign(value=np.inf, status='undefined_or_unbounded').to_csv(path,index=False)
            self.assertEqual(combine_evidence(folder,'r1').iloc[0].status,'undefined_or_unbounded')
            row.assign(schema='bad').to_csv(path,index=False)
            with self.assertRaises(ValueError): combine_evidence(folder,'r1')


if __name__=='__main__': unittest.main()

