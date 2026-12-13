import { gridIndex } from './core.mjs';

export const GEOMETRY_METRICS = {
  resolution: {label:'局部分辨率',note:'相距相同角度时，原始表示的变化量；以全球面积加权中位数为 1。'},
  anisotropy: {label:'方向各向异性',note:'局部最大／最小方向变化率之比；1 表示各方向近似一致。灰色表示某个方向无法区分。'},
  collision: {label:'远距离混叠率',note:'距该点至少 30° 的位置中，表示距离小于全球典型局部步长变化量的比例。'},
};

export function validateGeometry(data) {
  if (!data || typeof data!=='object' || !data.grid || !data.fields || !data.summary || !data.config)throw new Error('几何诊断响应不完整。');
  const {nlat,nlon,longitudes,latitudes}=data.grid;
  if (!Number.isInteger(nlat) || nlat<16 || nlat>32 || nlon!==2*nlat || longitudes?.length!==nlon || latitudes?.length!==nlat)throw new Error('几何诊断网格无效。');
  for (const key of Object.keys(GEOMETRY_METRICS)) {
    const values=data.fields[key];
    if (!Array.isArray(values) || values.length!==nlat*nlon || values.some(v=>v!==null && (typeof v!=='number' || !Number.isFinite(v) || v<0)))throw new Error(`几何诊断 ${key} 无效。`);
  }
  return data;
}

export function geometryReadout(result,point,metric) {
  if (!result)return null;
  const index=gridIndex(point.lon,point.lat,result.grid.nlat,result.grid.nlon);
  const value=result.fields[metric][index];
  return {value,cellLon:result.grid.longitudes[index%result.grid.nlon],cellLat:result.grid.latitudes[Math.floor(index/result.grid.nlon)]};
}
