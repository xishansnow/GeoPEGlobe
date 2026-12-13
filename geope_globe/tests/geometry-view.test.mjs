import test from 'node:test';
import assert from 'node:assert/strict';
import {validateGeometry,geometryReadout} from '../web/geometry-view.mjs';
import {createState,parseWorkspace} from '../web/state.mjs';

test('position readout selects the map cell and keeps undefined values explicit',()=>{
  const grid={nlat:16,nlon:32,longitudes:Array.from({length:32},(_,i)=>-180+(i+.5)*360/32),
    latitudes:Array.from({length:16},(_,i)=>90-(i+.5)*180/16)};
  const fields=Object.fromEntries(['resolution','anisotropy','collision'].map(key=>[key,Array(512).fill(1)]));
  fields.anisotropy[0]=null;
  const result=validateGeometry({grid,fields,summary:{},config:{encoder:'xyz'}});
  assert.equal(geometryReadout(result,{lon:-179,lat:89},'anisotropy').value,null);
  assert.equal(geometryReadout(result,{lon:0,lat:0},'resolution').value,1);
});

test('geometry mode and diagnostic settings survive workspace export',()=>{
  const state=createState();
  Object.assign(state.view,{mode:'geometry',geometryMetric:'collision',geometryStep:5,geometryGrid:24});
  const restored=parseWorkspace(JSON.stringify(state));
  assert.equal(restored.view.mode,'geometry');
  assert.equal(restored.view.geometryMetric,'collision');
  assert.equal(restored.view.geometryStep,5);
  assert.equal(restored.view.geometryGrid,24);
});
