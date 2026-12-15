/*************************************************************
 EXPORT 3-CSB-1KM — FIELD-LEVEL JOINT (LST, p) HISTOGRAM ON REAL FIELDS,
 WITH LST AGGREGATED TO 1 KM BEFORE FIELD EXTRACTION

 Identical to Export 3-CSB except for one step: before field means are
 computed, each scene's 30-m LST is replaced by the mean of its 1-km cell
 (33 x 33 Landsat pixels, aligned with the 30-m grid). The 1-km mean uses
 all valid LST pixels in the cell (any crop, irrigated or not, other land),
 so coarse cells mix temperatures across fields and irrigation classes,
 as MODIS pixels do.

 Everything else is unchanged: the same CSB polygons, crop masks,
 irrigation probabilities, validity masks (computed from the 30-m LST),
 field rules, bins and output columns. Field identities, field p,
 n_fields and frac_lst_of_crop should therefore match Export 3-CSB
 exactly; only the field LST differs.

 For each CSB polygon and scene, over the polygon's crop pixels
 (crop = that year's CDL mask carried by the irrigation map):
     field LST = mean of the 1-km LST over valid crop pixels (no offset)
     field p   = mean irrigation probability of crop pixels
 A polygon counts as a field if
     crop covers >= MIN_CROP_FRAC of the polygon, and
     >= MIN_VALID_FRAC of its crop pixels have valid 30-m LST (0–60 C).

 Histogram column 'field_hist' counts FIELDS:
     code = lst_bin * 20 + p_bin   (same coding as Exports 1 and 3)
 Python decodes:  p_bin = code % 20 ;  lst_bin = code // 20

 Output: Google Drive folders LST_csb_hist_<crop>_1km
 TEST = true runs one task (maize, 2012, part 0) and prints the LST
 projection scale, which should be 30.
 *************************************************************/

var CHECK_ONLY = false;           // true = only print the checks (no tasks)
var TEST       = true;            // true = one test task; set false for the full run

// ── Field polygons (USDA NASS Crop Sequence Boundaries, Nebraska) ──
var CSB_ASSET = 'projects/nass-csb/assets/CSB1825_rev23/CSBNE1825';
var MIN_FIELD_HA = 10;            // drop corners and slivers (center pivots are ~50 ha)
var csb = ee.FeatureCollection(CSB_ASSET)
  .filter(ee.Filter.gte('CSBACRES', MIN_FIELD_HA * 2.47105))     // CSBACRES is in acres
  .select(['CNTYFIPS']);                                          // geometry + county

var LandsatLST = require('users/sofiaermida/landsat_smw_lst:modules/Landsat_LST.js');
var BBE        = require('users/sofiaermida/landsat_smw_lst:modules/broadband_emiss.js');
var use_ndvi   = false;

// ── Crops and their probability maps ─────────────────────
var ANNUAL_FOLDER = 'projects/yield-lst/assets/annual_maps/';
var CROPS = [
  {name: 'maize', prefix: 'NE_p_irrigated_'},
  {name: 'soy',   prefix: 'NE_p_irrigated_soy_'}
];
var RUN_CROPS  = TEST ? ['maize'] : ['maize', 'soy'];
var START_YEAR = TEST ? 2012 : 2003;
var END_YEAR   = TEST ? 2012 : 2023;
var N_PARTS    = 4;                           // tasks per crop-year, split by county
var RUN_PARTS  = TEST ? [0] : [0, 1, 2, 3];   // full run: 2 crops x 21 years x 4 parts = 168 tasks

// ── Region ────────────────────────────────────────────────
var counties = ee.FeatureCollection('TIGER/2016/Counties')
  .filter(ee.Filter.eq('STATEFP', '31'))
  .sort('GEOID');
var countyList = counties.toList(200);
var N_COUNTIES = 93;

var satellites = ['L5', 'L7', 'L8', 'L9'];

// ── Binning (same as Exports 1 and 3) ─────────────────────
var LST_MIN_C = 0, LST_MAX_C = 60, LST_BIN_W = 1;
var N_LST_BINS = (LST_MAX_C - LST_MIN_C) / LST_BIN_W;   // 60
var P_BIN_W = 0.05, N_P_BINS = 20;

// ── Field rules (same as Export 3) ────────────────────────
var MIN_CROP_FRAC  = 0.25;
var MIN_VALID_FRAC = 0.5;

// ── Coarse resolution ─────────────────────────────────────
var COARSE_FACTOR = 33;           // 33 x 30 m = 990 m

var TILE_SCALE = 16;
var MAX_PIXELS = 1e13;


// ═════════════════════════════════════════════════════════
// Step 0: check the CSB asset
// ═════════════════════════════════════════════════════════
var csbFull = ee.FeatureCollection(CSB_ASSET);
print('CSB polygons in Nebraska:', csbFull.size());
print('CSB attributes:', csbFull.first().propertyNames());
print('Example polygon:', csbFull.first());
// check the county match used below (should be a few thousand, not 0)
var chase = ee.Feature(counties.filter(ee.Filter.eq('NAME', 'Chase')).first());
var chaseFp = ee.String(chase.get('COUNTYFP')), chaseNum = ee.Number.parse(chaseFp);
print('CNTYFIPS of first polygon (value, type):', csbFull.first().get('CNTYFIPS'),
      ee.Algorithms.ObjectType(csbFull.first().get('CNTYFIPS')));
print('Chase County polygons matched by CNTYFIPS:', csb.filter(ee.Filter.inList('CNTYFIPS',
      ee.List([chaseFp, chaseNum, chaseNum.format('%d'), chaseNum.toInt()]))).size());
Map.centerObject(counties.filter(ee.Filter.eq('NAME', 'Chase')), 10);
Map.addLayer(csbFull.filterBounds(counties.filter(ee.Filter.eq('NAME', 'Chase'))), {color: 'yellow'}, 'CSB fields, Chase County');


// ═════════════════════════════════════════════════════════
// Helpers
// ═════════════════════════════════════════════════════════
function getAnnualProbImage(prefix, yearInt) {
  return ee.Image(ANNUAL_FOLDER + prefix + yearInt).select([0]).rename('p_irrigated');
}

function buildMergedLST(geom, startDate, endDate) {
  var merged = ee.ImageCollection([]);
  satellites.forEach(function (sat) {
    var coll = LandsatLST.collection(sat, startDate, endDate, geom, use_ndvi);
    coll = coll.map(BBE.addBand(true));
    merged = merged.merge(coll.map(function (img) {
      return ee.Image(img).select('LST').copyProperties(img, img.propertyNames());
    }));
  });
  return merged;
}

// Replace each 30-m LST pixel with the mean of its 1-km cell.
// The mean uses all valid pixels in the cell, whatever the land cover,
// so coarse cells mix fields and irrigation classes as MODIS pixels do.
function lstTo1km(lstC, validMask) {
  var proj   = lstC.projection();                          // the scene's 30-m grid
  var coarse = lstC.updateMask(validMask)
    .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1200})
    .reproject(proj.scale(COARSE_FACTOR, COARSE_FACTOR));  // 990-m cells aligned with the 30-m grid
  return coarse.reproject(proj).rename('LST_C');           // back onto the 30-m grid
}


// ═════════════════════════════════════════════════════════
// One county × scene feature
// ═════════════════════════════════════════════════════════
function featureForScene(countyFt, fields, cropName, yearInt, pImg, nCrop, img) {
  img = ee.Image(img);
  var geom = countyFt.geometry();

  var dateStr = ee.Date(img.get('system:time_start')).format('YYYY-MM-dd');
  var timeStr = ee.Date(img.get('system:time_start')).format('HH:mm:ss');
  var sceneId = ee.String(ee.Algorithms.If(img.get('LANDSAT_PRODUCT_ID'),
    img.get('LANDSAT_PRODUCT_ID'), img.get('system:index')));

  var lstC      = img.select('LST').subtract(273.15).rename('LST_C');
  var cropMask  = pImg.mask();
  var validMask = lstC.gte(LST_MIN_C).and(lstC.lte(LST_MAX_C));   // from the 30-m LST
  var good      = validMask.and(cropMask);

  // NEW: aggregate to 1 km. The masks above stay at 30 m, so the same
  // pixels and fields are used as in Export 3-CSB; only the LST changes.
  lstC = lstTo1km(lstC, validMask);

  var nValid = ee.Number(ee.Dictionary(lstC.updateMask(good).reduceRegion({
    reducer: ee.Reducer.count(), geometry: geom, scale: 30,
    tileScale: TILE_SCALE, maxPixels: MAX_PIXELS
  })).get('LST_C', 0));
  var fracValid = ee.Number(ee.Algorithms.If(nCrop.gt(0), nValid.divide(nCrop), 0));

  // field means over each CSB polygon (30 m pixels)
  var stack = ee.Image.cat([
    lstC.updateMask(good).rename('lst'),          // mean 1-km LST over valid crop pixels
    pImg.updateMask(cropMask).rename('p'),        // mean over crop pixels
    cropMask.unmask(0).rename('crop_frac'),       // fraction of polygon that is this crop
    good.unmask(0).rename('good_frac')            // fraction of polygon that is valid crop
  ]);
  var stats = stack.reduceRegions({
    collection: fields, reducer: ee.Reducer.mean(), scale: 30,
    crs: 'EPSG:5070', tileScale: TILE_SCALE
  });
  var isField = stats
    .filter(ee.Filter.gte('crop_frac', MIN_CROP_FRAC))
    .filter(ee.Filter.notNull(['lst', 'p']))
    .map(function (f) {
      var cf = ee.Number(f.get('crop_frac')).max(1e-6);
      return f.set('valid_share', ee.Number(f.get('good_frac')).divide(cf));
    })
    .filter(ee.Filter.gte('valid_share', MIN_VALID_FRAC))
    .map(function (f) {
      var lb = ee.Number(f.get('lst')).subtract(LST_MIN_C).divide(LST_BIN_W)
        .floor().min(N_LST_BINS - 1).max(0);
      var pb = ee.Number(f.get('p')).divide(P_BIN_W).floor().min(N_P_BINS - 1).max(0);
      return f.set('code', lb.multiply(N_P_BINS).add(pb).int());
    });

  var hist = ee.Dictionary(isField.aggregate_histogram('code'));
  var pairs = hist.keys().map(function (k) {
    return ee.List([ee.Number.parse(k), hist.get(k)]);
  });

  return ee.Feature(null, countyFt.toDictionary(['STATEFP','COUNTYFP','NAME','GEOID'])).set({
    year: yearInt, season: 'JJAUG', crop: cropName, field_source: 'CSB',
    lst_resolution: '1km',
    date: dateStr, time: timeStr, satellite: img.get('SPACECRAFT_ID'), scene_id: sceneId,
    n_crop_pix: nCrop, n_lst_valid_pix: nValid, frac_lst_of_crop: fracValid,
    n_fields: isField.size(), field_hist: pairs
  });
}


// ═════════════════════════════════════════════════════════
// Per crop × year × part table
// ═════════════════════════════════════════════════════════
function buildTable(crop, yearInt, part) {
  var pImg = getAnnualProbImage(crop.prefix, yearInt);
  var yStr = '' + yearInt;
  var per = Math.ceil(N_COUNTIES / N_PARTS);
  var sub = ee.FeatureCollection(countyList.slice(part * per, Math.min((part + 1) * per, N_COUNTIES)));
  return ee.FeatureCollection(sub.map(function (c) {
    c = ee.Feature(c);
    var g = c.geometry();
    // each polygon belongs to the county CSB assigns it to (no double counting).
    // CNTYFIPS may be stored as text ('105', '1' or '001') or as a number, so match all forms.
    var fp = ee.String(c.get('COUNTYFP'));
    var fpNum = ee.Number.parse(fp);
    var fields = csb.filter(ee.Filter.inList('CNTYFIPS',
      ee.List([fp, fpNum, fpNum.format('%d'), fpNum.toInt()])));
    var nCrop = ee.Number(ee.Dictionary(pImg.reduceRegion({
      reducer: ee.Reducer.count(), geometry: g, scale: 30,
      tileScale: TILE_SCALE, maxPixels: MAX_PIXELS
    })).get('p_irrigated', 0));
    return buildMergedLST(g, yStr + '-07-01', yStr + '-09-01')
      .map(function (img) { return featureForScene(c, fields, crop.name, yearInt, pImg, nCrop, img); });
  }).flatten());
}


// ═════════════════════════════════════════════════════════
// Test: the LST band must keep its 30-m Landsat projection,
// otherwise the 1-km aggregation is wrong.
// ═════════════════════════════════════════════════════════
if (TEST) {
  var g0 = ee.Feature(countyList.get(0)).geometry();
  var img0 = ee.Image(buildMergedLST(g0, '2012-07-01', '2012-09-01').first());
  print('LST projection scale in m (should be 30):', img0.select('LST').projection().nominalScale());
}


// ═════════════════════════════════════════════════════════
// Queue tasks -> Google Drive (folders LST_csb_hist_<crop>_1km)
// ═════════════════════════════════════════════════════════
if (!CHECK_ONLY) {
  var nTasks = 0;
  CROPS.filter(function (c) { return RUN_CROPS.indexOf(c.name) >= 0; }).forEach(function (crop) {
    for (var yr = START_YEAR; yr <= END_YEAR; yr++) {
      RUN_PARTS.forEach(function (part) {
        var tag = 'LST_csb_hist_1km_' + crop.name + '_' + yr + '_JJAUG_part' + part;
        Export.table.toDrive({
          collection:     buildTable(crop, yr, part),
          description:    tag,
          folder:         'LST_csb_hist_' + crop.name + '_1km',
          fileNamePrefix: tag,
          fileFormat:     'CSV'
        });
        nTasks++;
      });
    }
  });
  print('Export 3-CSB-1km queued: ' + nTasks + ' tasks' + (TEST ? ' (TEST run)' : ''));
} else {
  print('CHECK_ONLY = true: no tasks queued. Check the schema above, then set CHECK_ONLY = false.');
}
