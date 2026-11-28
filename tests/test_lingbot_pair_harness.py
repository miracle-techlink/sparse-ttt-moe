"""CPU-only tests for the inference benchmark's sampler wrapper lifecycle."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

spec=importlib.util.spec_from_file_location('paired_lingbot_sampling',
     Path(__file__).resolve().parents[1]/'benchmarks'/'paired_lingbot_sampling.py')
paired=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


class Model:
    def __init__(self):
        self.qwenvl_with_expert=object()
        self._compiled_predict_velocity=None
    def predict_velocity(self,x):return x+1
    def sample_actions(self,x):return self._compiled_predict_velocity(x)


class CompileMock:
    def __init__(self,model):
        self.model=model;self.calls=[];self._dynamo=SimpleNamespace(reset=lambda:None)
    def compile(self,fn,**kwargs):
        self.calls.append((fn,kwargs))
        # Regression: when the outer wrapper is installed, the velocity
        # wrapper must already be callable, even after a previous stage.
        if getattr(fn,'__name__','')=='sample_actions':
            assert callable(self.model._compiled_predict_velocity)
        return fn


class PairedSamplerLifecycleTests(unittest.TestCase):
    def test_velocity_wrapper_exists_before_each_outer_compile(self):
        model=Model();base=model.qwenvl_with_expert;server=SimpleNamespace()
        compiler=CompileMock(model)
        for _ in range(3):
            sampler=paired.recreate_sampler(model,server,base,True,compiler)
            self.assertEqual(sampler(5),6)
            self.assertIs(server.sample_actions_fn,sampler)
        velocity_calls=[kwargs for fn,kwargs in compiler.calls if getattr(fn,'__name__','')=='predict_velocity']
        self.assertEqual(len(velocity_calls),3)
        self.assertEqual(velocity_calls[0],{'fullgraph':False,'dynamic':False,'options':{'triton.cudagraphs':False}})

    def test_uncompiled_stage_does_not_reuse_compiled_velocity(self):
        model=Model();base=model.qwenvl_with_expert;server=SimpleNamespace()
        compiler=CompileMock(model)
        paired.recreate_sampler(model,server,base,True,compiler)
        paired.recreate_sampler(model,server,base,False,compiler)
        self.assertIsNone(model._compiled_predict_velocity)
        self.assertIs(model.qwenvl_with_expert,base)


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch unavailable')
class PairedSamplerDynamoCpuTests(unittest.TestCase):
    def test_real_dynamo_resume_after_rewrap_and_hook_change(self):
        # Use real Dynamo graph breaks and a CPU eager backend to exercise the
        # guarded continuation without compiling GPU code or running training.
        from unittest import mock
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.qwenvl_with_expert=torch.nn.Identity()
                self._compiled_predict_velocity=None
                self._use_compile_predict_velocity=True
                self.scale=0.0
            def predict_velocity(self,x):
                return self.qwenvl_with_expert(x)+self.scale
            def sample_actions(self,x):
                # A data-dependent scalar forces a Dynamo resume boundary,
                # as in real sample_actions' flow loop.
                while x.sum().item()<2:
                    fn=self._compiled_predict_velocity
                    if fn is None:
                        fn=real_compile(self.predict_velocity,backend='eager')
                        self._compiled_predict_velocity=fn
                    x=fn(x)+1
                return x
        model=Tiny();server=SimpleNamespace();base=model.qwenvl_with_expert
        real_compile=torch.compile
        class Shim:
            _dynamo=torch._dynamo
            def compile(self,fn,**kwargs):return real_compile(fn,backend='eager',fullgraph=False)
        # Attach/detach represented by changing scale and creating a new
        # wrapper; each stage must see a callable velocity continuation.
        torch._dynamo.reset()
        for scale in (0.0,0.1,0.0):
            model.scale=scale
            sampler=paired.recreate_sampler(model,server,base,True,Shim())
            self.assertTrue(callable(model._compiled_predict_velocity))
            result=sampler(torch.zeros(1))
            self.assertTrue(bool(torch.isfinite(result).all()))
        torch._dynamo.reset()

    def test_registered_forward_hook_runs_after_recompile_and_stops_after_removal(self):
        real_compile=torch.compile
        class Shim:
            _dynamo=torch._dynamo
            def compile(self,fn,**kwargs):return real_compile(fn,backend='eager',fullgraph=False)
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.qwenvl_with_expert=torch.nn.Identity();self.expert=torch.nn.Identity()
            def predict_velocity(self,x):return self.expert(self.qwenvl_with_expert(x))
            def sample_actions(self,x):return self._compiled_predict_velocity(x)
        model=Tiny();base=model.qwenvl_with_expert;server=SimpleNamespace();shim=Shim()
        x=torch.ones(1)
        out=paired.recreate_sampler(model,server,base,True,shim)(x)
        self.assertTrue(torch.allclose(out,x))
        calls=[]
        def hook(mod,args,out):calls.append(1);return out+2
        registration=model.expert.register_forward_hook(hook)
        out=paired.recreate_sampler(model,server,base,True,shim)(x)
        self.assertTrue(torch.allclose(out,x+2))
        self.assertGreaterEqual(len(calls),1)
        registration.remove();num_calls=len(calls)
        out=paired.recreate_sampler(model,server,base,True,shim)(x)
        self.assertTrue(torch.allclose(out,x))
        self.assertEqual(len(calls),num_calls)
        torch._dynamo.reset()

    def test_pair_rebind_diagnostic_detects_visible_vs_stale_state(self):
        # Tiny CPU model emulates the benchmark contract, including a frozen
        # read, state rebind and synthetic write. CUDA sync is mocked: no GPU.
        from unittest import mock
        from dataclasses import dataclass
        import tempfile
        class Bank:
            def __init__(self,w1,w2,last_event=-1):self.w1=w1;self.w2=w2;self.last_event=last_event
        class Tiny:
            def __init__(self,stale=False):
                self.qwenvl_with_expert=object();self.handle=None;self.stale=stale
            def sample_actions(self,*args,noise,image_grid_thw):
                h=self.handle
                if h is not None and h.scale:
                    if h.track_reads:
                        for layer in h.read_calls:h.read_calls[layer]+=2
                    value=0.0 if self.stale else h.banks[0].w1.mean()
                    return noise+h.scale*value
                return noise
        class Handle:
            def __init__(self,model):
                self.model=model;model.handle=self;self.scale=.1;self.track_reads=False;self.read_calls={0:0}
                self.banks={0:Bank(torch.ones(1),torch.ones(1))};self.events=[]
            def prepare_synthetic_feedback(self,**kwargs):pass
            def feedback_synthetic(self,**kwargs):
                self.events.append(kwargs['event_id']);b=self.banks[0]
                b.w1.add_(0.1);b.w2.add_(0.1);b.last_event=kwargs['event_id']
            def close(self):self.model.handle=None
        def distribution(values):return {'n':len(values),'p50_ms':values[0]}
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(torch.cuda,'synchronize',lambda:None):
            for stale in (False,True):
                model=Tiny(stale);server=SimpleNamespace(config=SimpleNamespace(n_action_steps=50))
                args=SimpleNamespace(plugin_config={'scale':.1},compile=False,warmup=1,paired_max_warmup=4,
                     paired_stable_warmups=2,repeat=1,flow_steps=2,feedback_repeat=3,feedback_warmup=2,feedback_lr=.01,
                     seed=1,output=str(Path(tmp)/('stale' if stale else 'live')))
                kwargs=(args,model,server,(),None,torch.ones((1,2,3)),lambda m:Handle(m),distribution,torch,torch.nn.functional)
                if stale:
                    with self.assertRaisesRegex(RuntimeError,'state visibility'):paired.execute(*kwargs)
                    self.assertTrue(Path(args.output+'.partial.json').exists())
                else:
                    result=paired.execute(*kwargs)
                    self.assertTrue(result['state_visibility_diagnostic']['relative_signal_exceeds_3x_aa'])
                    fb=result['synthetic_feedback']
                    self.assertEqual(fb['updates']['n'],3)
                    self.assertEqual([e['event_id'] for e in fb['warmup_events']],[0,1])
                    self.assertEqual([e['event_id'] for e in fb['samples']],[2,3,4])
                    self.assertTrue(all(e['state_delta_l2_by_layer']['0']['w1_l2']>0 for e in fb['samples']))
                self.assertIsNone(model.handle)


    def test_paired_pipeline_preprocesses_only_requested_stages(self):
        from unittest import mock
        class Bank:
            def __init__(self,w1,w2,last_event=-1):self.w1=w1;self.w2=w2;self.last_event=last_event
        class Tiny:
            def __init__(self):self.qwenvl_with_expert=object();self.handle=None
            def sample_actions(self,*args,noise,image_grid_thw):
                h=self.handle
                if h is not None and h.scale:
                    if h.track_reads:
                        for layer in h.read_calls:h.read_calls[layer]+=2
                    return noise+h.scale*h.banks[0].w1.mean()
                return noise
        class Handle:
            def __init__(self,model):
                self.model=model;model.handle=self;self.scale=.1;self.track_reads=False;self.read_calls={0:0}
                self.banks={0:Bank(torch.ones(1),torch.ones(1))}
            def close(self):self.model.handle=None
        def distribution(values):return {'n':len(values),'p50_ms':values[0]}
        def prepare():
            with torch.inference_mode(False):return ((torch.ones(1),),torch.ones(1))
        def signature(items,grid):return [x.is_inference() for x in (*items,grid)]
        model=Tiny();server=SimpleNamespace(config=SimpleNamespace(n_action_steps=50))
        args=SimpleNamespace(plugin_config={'scale':.1},compile=False,warmup=1,paired_max_warmup=4,
             paired_stable_warmups=2,repeat=1,flow_steps=2,feedback_repeat=0,feedback_lr=.01,
             paired_pipeline=True,pipeline_warmup=2,pipeline_repeat=5,seed=1)
        with mock.patch.object(torch.cuda,'synchronize',lambda:None):
            result=paired.execute(args,model,server,(),None,torch.ones((1,2,3)),lambda m:Handle(m),
                    distribution,torch,torch.nn.functional,prepare=prepare,input_signature=signature,
                    expected_signature=[False,False])
        for stage in result['stages']:
            if stage['name']=='plugin_installed_scale_zero':self.assertNotIn('pipeline',stage)
            else:
                self.assertEqual(stage['pipeline']['timing']['n'],5)
                self.assertEqual(len(stage['pipeline']['warmup_ms']),2)
                self.assertTrue(stage['pipeline']['timings_graph_stable'])
                self.assertTrue(all(x==[False,False] for x in stage['pipeline']['input_is_inference']))
        self.assertIsNone(model.handle)


if __name__=='__main__':unittest.main()
