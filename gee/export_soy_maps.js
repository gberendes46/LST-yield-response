// ═════════════════════════════════════════════════════════════════
// EXPORT ANNUAL SOYBEAN IRRIGATION PROBABILITY MAPS AS GEOTIFFS
//   Finds only the assets named NE_p_irrigated_soy_YYYY in the folder
//   (all other files in the folder are skipped), and starts one export
//   to Google Drive per year. Download the files from Drive afterwards.
//
//   1. Run once with DRY_RUN = true and check the printed list.
//   2. Set DRY_RUN = false and run again.
//   3. Click "Run" on each task in the Tasks tab (or use the batch
//      button if you have the task-runner extension).
// ═════════════════════════════════════════════════════════════════

var FOLDER   = 'projects/ee-gfb46/assets/annual_maps';
var PATTERN  = /\/NE_p_irrigated_soy_(\d{4})$/;   // only these assets
var YEARS    = [2003, 2023];                        // first and last year to export
var DRIVE_FOLDER = 'NE_soy_irrigation_maps';
var DRY_RUN  = true;                                // true: only list what would be exported

// Data type of the output files. Match whatever the maize files on
// HydroShare use:
//   'float' - keep the probabilities as they are (0 to 1)
//   'uint8' - probability x 100, rounded, as integers 0-100 (files are
//             about 4 times smaller); masked pixels become 255
var OUTPUT_TYPE = 'float';

// ── list all assets in the folder (handles more than one page) ──
function listAll(parent) {
  var out = [], token = null;
  do {
    var params = {pageSize: 1000};
    if (token) params.pageToken = token;
    var res = ee.data.listAssets(parent, params);
    out = out.concat(res.assets || []);
    token = res.nextPageToken;
  } while (token);
  return out;
}

var assets = listAll(FOLDER)
  .filter(function (a) { return a.type === 'IMAGE' && PATTERN.test(a.id); })
  .map(function (a) { return {id: a.id, year: parseInt(a.id.match(PATTERN)[1], 10)}; })
  .filter(function (a) { return a.year >= YEARS[0] && a.year <= YEARS[1]; })
  .sort(function (a, b) { return a.year - b.year; });

print('Soybean maps found: ' + assets.length);
assets.forEach(function (a) { print(a.year + '  ' + a.id); });

// ── start one export per year ──
if (!DRY_RUN) {
  assets.forEach(function (a) {
    var img = ee.Image(a.id);
    var proj = img.projection().getInfo();   // keep the asset's own 30-m grid

    var out = img;
    var noData = null;
    if (OUTPUT_TYPE === 'uint8') {
      out = img.multiply(100).round().unmask(255).toUint8();
      noData = 255;
    } else {
      out = img.toFloat();
    }

    var params = {
      image: out,
      description: 'NE_p_irrigated_soy_' + a.year,
      fileNamePrefix: 'NE_p_irrigated_soy_' + a.year,
      folder: DRIVE_FOLDER,
      region: img.geometry(),
      crs: proj.crs,
      crsTransform: proj.transform,
      maxPixels: 1e13,
      fileFormat: 'GeoTIFF',
      formatOptions: {cloudOptimized: true}
    };
    if (noData !== null) params.formatOptions.noData = noData;

    Export.image.toDrive(params);
  });
  print('Started ' + assets.length + ' export tasks. Run them in the Tasks tab.');
}
