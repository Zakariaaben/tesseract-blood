// Standalone C++ Tesseract 5.5.5 reference oracle for Phase 1 comparison.
// Built ONLY inside tools/compare/bin/ to compare internal LSTM activations and
// decoded text against our pure-Blood implementation. Never linked by Blood.

#include <allheaders.h>
#include <tesseract/baseapi.h>

#include "imagedata.h"
#include "input.h"
#include "lstmrecognizer.h"
#include "networkio.h"
#include "networkscratch.h"
#include "plumbing.h"
#include "series.h"
#include "tessdatamanager.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace tesseract;

struct LayerDumpInfo {
  int index = 0;
  std::string spec;
  std::string name;
  bool int_mode = false;
  int batch = 0;
  int height = 0;
  int width = 0;
  int total_t = 0;
  int depth = 0;
};

static bool WriteNetworkIO(FILE *fp, const NetworkIO &io) {
  int32_t int_mode = io.int_mode() ? 1 : 0;
  int32_t batch = io.stride_map().Size(FD_BATCH);
  int32_t height = io.stride_map().Size(FD_HEIGHT);
  int32_t width = io.stride_map().Size(FD_WIDTH);
  int32_t total_t = io.Width();
  int32_t depth = io.NumFeatures();
  if (fwrite(&int_mode, sizeof(int32_t), 1, fp) != 1 ||
      fwrite(&batch, sizeof(int32_t), 1, fp) != 1 ||
      fwrite(&height, sizeof(int32_t), 1, fp) != 1 ||
      fwrite(&width, sizeof(int32_t), 1, fp) != 1 ||
      fwrite(&total_t, sizeof(int32_t), 1, fp) != 1 ||
      fwrite(&depth, sizeof(int32_t), 1, fp) != 1) {
    return false;
  }
  for (int t = 0; t < total_t; ++t) {
    if (io.int_mode()) {
      if (fwrite(io.i(t), sizeof(int8_t), depth, fp) != static_cast<size_t>(depth)) {
        return false;
      }
    } else {
      if (fwrite(io.f(t), sizeof(float), depth, fp) != static_cast<size_t>(depth)) {
        return false;
      }
    }
  }
  return true;
}

static bool WritePGM(const std::string &path, Pix *pix) {
  if (!pix) {
    return false;
  }
  Pix *gray = pixGetDepth(pix) == 8 ? pixClone(pix) : pixConvertTo8(pix, 0);
  if (!gray) {
    return false;
  }
  int w = pixGetWidth(gray);
  int h = pixGetHeight(gray);
  int wpl = pixGetWpl(gray);
  const l_uint32 *data = pixGetData(gray);
  FILE *fp = fopen(path.c_str(), "wb");
  if (!fp) {
    pixDestroy(&gray);
    return false;
  }
  fprintf(fp, "P5\n%d %d\n255\n", w, h);
  std::vector<uint8_t> row(static_cast<size_t>(w));
  bool ok = true;
  for (int y = 0; y < h; ++y) {
    const l_uint32 *line = data + y * wpl;
    for (int x = 0; x < w; ++x) {
      row[static_cast<size_t>(x)] = static_cast<uint8_t>(GET_DATA_BYTE(line, x));
    }
    if (fwrite(row.data(), 1, row.size(), fp) != row.size()) {
      ok = false;
      break;
    }
  }
  fclose(fp);
  pixDestroy(&gray);
  return ok;
}

static Pix *ReadRawGray(int width, int height, const std::string &path) {
  if (width <= 0 || height <= 0) {
    fprintf(stderr, "Invalid --raw-gray dimensions: %dx%d\n", width, height);
    return nullptr;
  }
  size_t expected = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    fprintf(stderr, "Failed to open raw gray file: %s\n", path.c_str());
    return nullptr;
  }
  std::vector<uint8_t> buf(expected);
  in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(expected));
  if (static_cast<size_t>(in.gcount()) != expected) {
    fprintf(stderr, "Short read on raw gray file %s: expected %zu bytes, got %zu\n",
            path.c_str(), expected, static_cast<size_t>(in.gcount()));
    return nullptr;
  }
  Pix *pix = pixCreate(width, height, 8);
  if (!pix) {
    return nullptr;
  }
  int wpl = pixGetWpl(pix);
  l_uint32 *data = pixGetData(pix);
  for (int y = 0; y < height; ++y) {
    l_uint32 *line = data + y * wpl;
    const uint8_t *src = buf.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
    for (int x = 0; x < width; ++x) {
      SET_DATA_BYTE(line, x, src[x]);
    }
  }
  return pix;
}

static bool NetworkIOEqual(const NetworkIO &a, const NetworkIO &b) {
  if (a.int_mode() != b.int_mode() || a.Width() != b.Width() ||
      a.NumFeatures() != b.NumFeatures()) {
    return false;
  }
  int total_t = a.Width();
  int depth = a.NumFeatures();
  for (int t = 0; t < total_t; ++t) {
    if (a.int_mode()) {
      if (memcmp(a.i(t), b.i(t), static_cast<size_t>(depth) * sizeof(int8_t)) != 0) {
        return false;
      }
    } else {
      if (memcmp(a.f(t), b.f(t), static_cast<size_t>(depth) * sizeof(float)) != 0) {
        return false;
      }
    }
  }
  return true;
}

// Non-polymorphic subclass exposing protected LSTMRecognizer internals
// (network_, sample_iteration_, randomizer_) with identical object layout.
class ProbeRecognizer : public LSTMRecognizer {
public:
  const Network *NetworkPtr() const {
    return network_;
  }

  Image PreparePreScaled(const ImageData &image_data, float *im_scale) const {
    if (network_ == nullptr) {
      return nullptr;
    }
    int min_width = network_->XScaleFactor();
    return Input::PrepareLSTMInputs(image_data, network_, min_width, im_scale);
  }

  bool DetectInverted(Image prescaled_pix, const NetworkIO &chosen_inputs) const {
    if (network_ == nullptr || prescaled_pix == nullptr) {
      return false;
    }
    TRand fresh_rand;
    int64_t seed = static_cast<int64_t>(sample_iteration_) * 0x10000001LL;
    fresh_rand.set_seed(seed);
    fresh_rand.IntRand();
    NetworkIO noninv_inputs;
    noninv_inputs.set_int_mode(IntInput());
    Input::PreparePixInput(network_->InputShape(), prescaled_pix, &fresh_rand, &noninv_inputs);
    return !NetworkIOEqual(noninv_inputs, chosen_inputs);
  }

  bool DumpTopLevelLayers(const NetworkIO &inputs, const std::string &out_prefix,
                          std::vector<LayerDumpInfo> *infos, NetworkIO *final_out) {
    if (network_ == nullptr) {
      return false;
    }
    TRand fresh_rand;
    int64_t seed = static_cast<int64_t>(sample_iteration_) * 0x10000001LL;
    fresh_rand.set_seed(seed);
    fresh_rand.IntRand();
    network_->SetRandomizer(&fresh_rand);
    NetworkScratch scratch;

    std::vector<Network *> layers;
    if (network_->type() == NT_SERIES) {
      const auto *series = static_cast<const Series *>(network_);
      layers = series->stack();
    } else {
      layers.push_back(network_);
    }

    NetworkIO cur_in = inputs;
    for (size_t i = 0; i < layers.size(); ++i) {
      NetworkIO cur_out;
      layers[i]->Forward(false, cur_in, nullptr, &scratch, &cur_out);

      std::string layer_path = out_prefix + ".layer_" + std::to_string(i) + ".bin";
      FILE *fl = fopen(layer_path.c_str(), "wb");
      if (!fl) {
        network_->SetRandomizer(&randomizer_);
        return false;
      }
      bool ok = WriteNetworkIO(fl, cur_out);
      fclose(fl);
      if (!ok) {
        network_->SetRandomizer(&randomizer_);
        return false;
      }

      LayerDumpInfo info;
      info.index = static_cast<int>(i);
      info.spec = layers[i]->spec();
      info.name = layers[i]->name();
      info.int_mode = cur_out.int_mode();
      info.batch = cur_out.stride_map().Size(FD_BATCH);
      info.height = cur_out.stride_map().Size(FD_HEIGHT);
      info.width = cur_out.stride_map().Size(FD_WIDTH);
      info.total_t = cur_out.Width();
      info.depth = cur_out.NumFeatures();
      infos->push_back(std::move(info));

      cur_in = std::move(cur_out);
    }

    if (final_out != nullptr) {
      *final_out = std::move(cur_in);
    }
    network_->SetRandomizer(&randomizer_);
    return true;
  }
};

static void PrintUsage(const char *prog) {
  fprintf(stderr,
          "Usage:\n"
          "  %s <traineddata> <image_path> <out_prefix> [--no-invert] [--dump-layers]\n"
          "  %s <traineddata> --raw-gray <w> <h> <raw_u8_path> <out_prefix> [--no-invert] [--dump-layers]\n",
          prog, prog);
}

int main(int argc, char **argv) {
  float invert_threshold = 0.7f;
  bool dump_layers = false;
  bool use_raw_gray = false;
  int raw_w = 0;
  int raw_h = 0;
  std::string raw_gray_path;
  std::vector<std::string> positional;

  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i], "--no-invert") == 0) {
      invert_threshold = 0.0f;
    } else if (strcmp(argv[i], "--dump-layers") == 0) {
      dump_layers = true;
    } else if (strcmp(argv[i], "--raw-gray") == 0) {
      if (i + 3 >= argc) {
        fprintf(stderr, "--raw-gray requires <w> <h> <raw_u8_path>\n");
        PrintUsage(argv[0]);
        return 2;
      }
      use_raw_gray = true;
      raw_w = atoi(argv[++i]);
      raw_h = atoi(argv[++i]);
      raw_gray_path = argv[++i];
    } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
      PrintUsage(argv[0]);
      return 0;
    } else {
      positional.emplace_back(argv[i]);
    }
  }

  std::string traineddata_path;
  std::string image_path;
  std::string out_prefix;
  if (use_raw_gray) {
    if (positional.size() == 2) {
      traineddata_path = positional[0];
      out_prefix = positional[1];
    } else if (positional.size() == 3) {
      traineddata_path = positional[0];
      image_path = positional[1];
      out_prefix = positional[2];
    } else {
      PrintUsage(argv[0]);
      return 2;
    }
  } else {
    if (positional.size() != 3) {
      PrintUsage(argv[0]);
      return 2;
    }
    traineddata_path = positional[0];
    image_path = positional[1];
    out_prefix = positional[2];
  }

  TessdataManager mgr;
  if (!mgr.Init(traineddata_path.c_str())) {
    fprintf(stderr, "Failed to load traineddata: %s\n", traineddata_path.c_str());
    return 1;
  }

  ProbeRecognizer rec;
  // Pass empty lang so dictionary is skipped (pure Phase 1 LSTM comparison).
  if (!rec.Load(nullptr, "", &mgr)) {
    fprintf(stderr, "Failed to load LSTMRecognizer from %s\n", traineddata_path.c_str());
    return 1;
  }

  Pix *gray_pix = nullptr;
  if (use_raw_gray) {
    gray_pix = ReadRawGray(raw_w, raw_h, raw_gray_path);
    if (!gray_pix) {
      return 1;
    }
  } else {
    Pix *raw_pix = pixRead(image_path.c_str());
    if (!raw_pix) {
      fprintf(stderr, "Failed to read image: %s\n", image_path.c_str());
      return 1;
    }
    gray_pix = pixGetDepth(raw_pix) == 8 ? pixClone(raw_pix) : pixConvertTo8(raw_pix, 0);
    pixDestroy(&raw_pix);
  }

  // Build ImageData with the whole image (matches PSM_RAW_LINE).
  // ImageData consumes ownership of gray_pix via SetPix.
  ImageData img_data(false, Image(gray_pix));

  // Dump the exact PreScaled 8-bit grayscale image before running LSTM forward.
  float pre_scale = 1.0f;
  Image prescaled = rec.PreparePreScaled(img_data, &pre_scale);
  if (prescaled == nullptr) {
    fprintf(stderr, "PrepareLSTMInputs (PreScale) failed\n");
    return 1;
  }
  int prescaled_w = pixGetWidth(prescaled);
  int prescaled_h = pixGetHeight(prescaled);
  std::string prescaled_path = out_prefix + ".prescaled.pgm";
  if (!WritePGM(prescaled_path, prescaled)) {
    fprintf(stderr, "Failed to write prescaled PGM: %s\n", prescaled_path.c_str());
    prescaled.destroy();
    return 1;
  }

  float scale_factor = 1.0f;
  NetworkIO inputs;
  NetworkIO outputs;
  if (!rec.RecognizeLine(img_data, invert_threshold, false, true, false, &scale_factor, &inputs,
                         &outputs)) {
    fprintf(stderr, "RecognizeLine failed\n");
    prescaled.destroy();
    return 1;
  }

  bool inverted = rec.DetectInverted(prescaled, inputs);
  prescaled.destroy();

  std::vector<LayerDumpInfo> layer_infos;
  if (dump_layers) {
    NetworkIO layer_final;
    if (!rec.DumpTopLevelLayers(inputs, out_prefix, &layer_infos, &layer_final)) {
      fprintf(stderr, "DumpTopLevelLayers failed\n");
      return 1;
    }
    if (!NetworkIOEqual(layer_final, outputs)) {
      fprintf(stderr,
              "Warning: final dumped layer output differs slightly from RecognizeLine output\n");
    }
  }

  // Dump preprocessed input tensor and final softmax output tensor as raw binary.
  std::string in_path = out_prefix + ".input.bin";
  std::string out_path = out_prefix + ".output.bin";
  std::string meta_path = out_prefix + ".meta.txt";

  FILE *fin = fopen(in_path.c_str(), "wb");
  if (!fin || !WriteNetworkIO(fin, inputs)) {
    fprintf(stderr, "Failed to write %s\n", in_path.c_str());
    if (fin) fclose(fin);
    return 1;
  }
  fclose(fin);

  FILE *fout = fopen(out_path.c_str(), "wb");
  if (!fout || !WriteNetworkIO(fout, outputs)) {
    fprintf(stderr, "Failed to write %s\n", out_path.c_str());
    if (fout) fclose(fout);
    return 1;
  }
  fclose(fout);

  // Decode labels with simple argmax-CTC (Phase 1) AND recoder-based LabelsFromOutputs.
  std::vector<int> labels, xcoords;
  rec.LabelsFromOutputs(outputs, &labels, &xcoords);
  std::string decoded_rec = rec.DecodeLabels(labels);

  // Greedy argmax CTC directly from softmax outputs.
  std::vector<int> greedy_labels;
  int prev = -1;
  for (int t = 0; t < outputs.Width(); ++t) {
    int best = outputs.BestLabel(t, nullptr);
    if (best != prev) {
      if (best != rec.null_char()) {
        greedy_labels.push_back(best);
      }
      prev = best;
    }
  }
  std::string decoded_greedy = rec.DecodeLabels(greedy_labels);

  FILE *fmeta = fopen(meta_path.c_str(), "wb");
  if (!fmeta) {
    fprintf(stderr, "Failed to open %s for writing\n", meta_path.c_str());
    return 1;
  }
  fprintf(fmeta, "network_str=%s\n", rec.GetNetwork());
  fprintf(fmeta, "is_int_mode=%d\n", rec.IsIntMode() ? 1 : 0);
  fprintf(fmeta, "int_input=%d\n", rec.IntInput() ? 1 : 0);
  fprintf(fmeta, "num_inputs=%d\n", rec.NumInputs());
  fprintf(fmeta, "num_outputs=%d\n", rec.NumOutputs());
  fprintf(fmeta, "null_char=%d\n", rec.null_char());
  fprintf(fmeta, "scale_factor=%.9g\n", scale_factor);
  fprintf(fmeta, "prescaled_shape=%dx%d\n", prescaled_w, prescaled_h);
  fprintf(fmeta, "inverted=%d\n", inverted ? 1 : 0);
  fprintf(fmeta, "input_shape=%dx%dx%dx%d\n", inputs.stride_map().Size(FD_BATCH),
          inputs.stride_map().Size(FD_HEIGHT), inputs.stride_map().Size(FD_WIDTH),
          inputs.NumFeatures());
  fprintf(fmeta, "output_shape=%dx%d\n", outputs.Width(), outputs.NumFeatures());
  if (dump_layers) {
    fprintf(fmeta, "num_layers=%zu\n", layer_infos.size());
    for (const auto &info : layer_infos) {
      fprintf(fmeta, "layer_%d=%s|%s|%dx%dx%dx%d\n", info.index, info.spec.c_str(),
              info.name.c_str(), info.batch, info.height, info.width, info.depth);
    }
  }
  fprintf(fmeta, "greedy_text=%s\n", decoded_greedy.c_str());
  fprintf(fmeta, "rec_text=%s\n", decoded_rec.c_str());
  fclose(fmeta);

  printf("%s\n", decoded_greedy.c_str());
  return 0;
}
