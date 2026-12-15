// =====================================================================
// Statewide Nebraska map for Fig. 1: satellite basemap + CDL maize/soybean
// + a box marking the Chase County zoom shown in the Landsat/MODIS panels.
// Exports several versions to Google Drive as GeoTIFFs (RGB, 8-bit) so
// the axes, scale bar and labels can be added in Python.
// =====================================================================

// ---------------- settings ----------------
var YEAR   = 2022;                 // same year as the July 2022 zoom panels
var SCALE  = 100;                  // export resolution in metres (100 m ~ 7,000 x 3,500 px)
var CRS    = 'EPSG:4326';          // lon/lat, so Python axes are simply degrees
var FOLDER = 'GEE_statewide';      // Drive folder (created if missing)

// Zoom area of the Landsat/MODIS panels (Chase County; from the Fig. 1 axes)
var BOX = ee.Geometry.Rectangle([-102.04, 40.39, -101.67, 40.66]);

// Colours: match Extended Data Fig. 1 (maize yellow, soybean green)
var MAIZE_COL = 'f2c500';
var SOY_COL   = '2f8f3a';
var BOX_COL   = '000000';

// ---------------- geometry ----------------
var NE = ee.FeatureCollection('TIGER/2018/States')
           .filter(ee.Filter.eq('NAME', 'Nebraska'));
var neGeom = NE.geometry();
var REGION = neGeom.bounds().buffer(15000).bounds();   // export rectangle with a small margin
print('Export extent (use for imshow extent in Python):', REGION.coordinates());

// ---------------- basemap: Landsat 8/9 true colour, July–August median ----------------
function maskL89(img) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0)        // dilated cloud
               .and(qa.bitwiseAnd(1 << 3).eq(0)) // cloud
               .and(qa.bitwiseAnd(1 << 4).eq(0)); // cloud shadow
  return img.select(['SR_B4', 'SR_B3', 'SR_B2'])
            .multiply(0.0000275).add(-0.2)
            .updateMask(clear)
            .copyProperties(img, ['system:time_start']);
}
var landsat = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
  .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
  .filterBounds(neGeom)
  .filterDate(YEAR + '-07-01', YEAR + '-08-31')
  .map(maskL89)
  .median();

var trueColor = landsat.visualize({min: 0.0, max: 0.25, gamma: 1.2});
// desaturated version (lets the crop colours stand out)
var grey = landsat.reduce(ee.Reducer.mean()).visualize({min: 0.0, max: 0.25, gamma: 1.2});
// plain light background
var plain = ee.Image.constant([235, 235, 235]).visualize({min: 0, max: 255});
var white = ee.Image.constant([255, 255, 255]).visualize({min: 0, max: 255});

// ---------------- CDL maize / soybean ----------------
function cropLayer(year, opacity) {
  var cdl = ee.Image('USDA/NASS/CDL/' + year).select('cropland');
  var cls = ee.Image(0).where(cdl.eq(1), 1)      // maize
                       .where(cdl.eq(5), 2)      // soybean
                       .selfMask();
  return cls.visualize({min: 1, max: 2, palette: [MAIZE_COL, SOY_COL], opacity: opacity});
}

// ---------------- outlines ----------------
var stateLine = ee.Image().byte().paint(NE, 1, 2).visualize({palette: ['333333']});
var boxLine   = ee.Image().byte().paint(ee.FeatureCollection([ee.Feature(BOX)]), 1, 6)
                  .visualize({palette: [BOX_COL]});

// Compose: white outside Nebraska, background + crops inside, then outlines
function compose(background, crops, withBox) {
  var img = white
    .blend(background.clip(neGeom))
    .blend(crops.clip(neGeom))
    .blend(stateLine);
  return withBox ? img.blend(boxLine) : img;
}

// ---------------- versions ----------------
var V = {
  // A: true-colour basemap with semi-transparent crop overlay and zoom box
  A_truecolor_cdl_box:  compose(trueColor, cropLayer(YEAR, 0.75), true),
  // B: grey basemap, opaque crops (crops read best), zoom box
  B_grey_cdl_box:       compose(grey, cropLayer(YEAR, 0.95), true),
  // C: plain light background, crops only (cleanest), zoom box
  C_plain_cdl_box:      compose(plain, cropLayer(YEAR, 1.0), true),
  // D: as B but without the box (draw the box in Python instead)
  D_grey_cdl_nobox:     compose(grey, cropLayer(YEAR, 0.95), false),
  // E: true-colour basemap only, no crops (to overlay crops in Python if needed)
  E_truecolor_only:     compose(trueColor, ee.Image().byte().selfMask().visualize({palette: ['000000']}), false)
};

// Fields across years: same plain style for several years (CDL covers Nebraska for all of these)
var YEARS = [2008, 2013, 2018, 2023];
YEARS.forEach(function (y) {
  V['F_plain_cdl_' + y] = compose(plain, cropLayer(y, 1.0), true);
});

// ---------------- preview ----------------
Map.centerObject(neGeom, 7);
Map.addLayer(V.A_truecolor_cdl_box, {}, 'A true colour + CDL');
Map.addLayer(V.B_grey_cdl_box, {}, 'B grey + CDL', false);
Map.addLayer(V.C_plain_cdl_box, {}, 'C plain + CDL', false);

// ---------------- exports ----------------
Object.keys(V).forEach(function (name) {
  Export.image.toDrive({
    image: V[name],
    description: 'NE_statewide_' + name + '_' + SCALE + 'm',
    folder: FOLDER,
    fileNamePrefix: 'NE_statewide_' + name + '_' + SCALE + 'm',
    region: REGION,
    scale: SCALE,
    crs: CRS,
    maxPixels: 1e10,
    fileFormat: 'GeoTIFF'
  });
});

// Also export the zoom box as a GeoJSON so Python can draw it exactly
Export.table.toDrive({
  collection: ee.FeatureCollection([ee.Feature(BOX, {name: 'Chase County zoom'})]),
  description: 'NE_zoom_box',
  folder: FOLDER,
  fileNamePrefix: 'NE_zoom_box',
  fileFormat: 'GeoJSON'
});
