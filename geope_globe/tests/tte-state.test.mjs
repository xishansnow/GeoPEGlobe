import test from 'node:test';
import assert from 'node:assert/strict';
import {createState, encoderDefaults, parseWorkspace, validateEvaluation, configurationName} from '../web/state.mjs';
import {bandlimitLabel, budgetSummary, spectrumSummary, renderProfile} from '../web/charts.js';

function tteResult(encoder='tte') {
  const n=16*32,blank=Array(n).fill(null);
  return {config:{encoder},grid:{nlat:16,nlon:32,longitudes:Array(32).fill(0),latitudes:Array(16).fill(0)},
    fields:{raw_similarity:Array(n).fill(1),channel:Array(n).fill(.2),energy:blank,kernel:blank,similarity:blank,band_energy:blank},
    spectrum:null,
    info:{encoder,analysis_kind:'raw_only',representation_stage:encoder==='tte_pe'?'voronoi_pe':'final_embedding',feature_count:2,rank:null,bandlimited:null,actual_max_degree:null,
      band_complete:false,band_energy:null,channels:[{name:'TTE 0'},{name:'TTE 1'}]},
    point:{lon:0,lat:0,features:[.6,.8],raw_norm:1,energy:null,metric:null,eigenvalues:[null,null],sensitivity:null},
    profile:{angles:[0],raw_similarity:[1],similarity:[null],kernel:[null]},
    neighborhood:{definition:'tangent_exponential_map',radius_degrees:20,step_degrees:2,center_index:0,
      points:[{lon:0,lat:0,distance_degrees:0,similarity:1}]}};
}

test('TTE workspace round trip keeps learned encoder selectable',()=>{
  const state=createState();state.slots.b.config=encoderDefaults('tte');
  const restored=parseWorkspace(JSON.stringify(state));
  assert.equal(restored.slots.b.config.encoder,'tte');
  assert.match(configurationName(restored.slots.b.config),/TTE/);
});

test('learnable TTE PE is a separate choice from final TTE embedding',()=>{
  const state=createState();state.slots.a.config=encoderDefaults('tte_pe');
  const restored=parseWorkspace(JSON.stringify(state));
  assert.equal(restored.slots.a.config.encoder,'tte_pe');
  assert.match(configurationName(restored.slots.a.config),/Voronoi.*PE/);
  assert.match(configurationName(encoderDefaults('tte')),/最终嵌入/);
  assert.equal(validateEvaluation(tteResult('tte_pe')).info.representation_stage,'voronoi_pe');
});

test('TTE response accepts raw fields while refusing invented subspace values',()=>{
  const response=tteResult();
  assert.equal(validateEvaluation(response),response);
  response.fields.energy[0]=.5;
  assert.throws(()=>validateEvaluation(response),/TTE.*共同空间|TTE.*不适用/);
});

test('TTE captions do not claim a rank or spectrum',()=>{
  const response=tteResult();
  assert.match(bandlimitLabel(response.info),/最终嵌入.*无球谐分析/);
  assert.match(spectrumSummary(response),/未计算/);
  const comparison=budgetSummary(response.info,{feature_count:3,rank:3,bandlimited:true,actual_max_degree:1});
  assert.match(comparison.text,/TTE/);
  assert.doesNotMatch(comparison.text,/r null/);
});

test('advanced route chart labels TTE curve as unavailable',()=>{
  const container={innerHTML:'',textContent:''};
  renderProfile(container,{a:tteResult()},'kernel');
  assert.match(container.innerHTML,/A.*TTE 未计算/);
  assert.doesNotMatch(container.innerHTML,/>━ A</);
});
