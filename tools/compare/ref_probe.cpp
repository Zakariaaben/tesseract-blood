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

static void WriteNetworkIO(FILE *fp, const NetworkIO &io) {
  int32_t int_mode = io.int_mode() ? 1 : 0;
  int32_t batch = io.stride_map().Size(FD_BATCH);
  int32_t height = io.stride_map().Size(FD_HEIGHT);
  int32_t width = io.stride_map().Size(FD_WIDTH);
  int32_t total_t = io.Width();
  int32_t depth = io.NumFeatures();
  fwrite(&int_mode, sizeof(int32_t), 1, fp);
  fwrite(&batch, sizeof(int32_t), 1, fp);
  fwrite(&height, sizeof(int32_t), 1, fp);
  fwrite(&width, sizeof(int32_t), 1, fp);
  fwrite(&total_t, sizeof(int32_t), 1, fp);
  fwrite(&depth, sizeof(int32_t), 1, fp);
  for (int t = 0; t < total_t; ++t) {
    if (io.int_mode()) {
      fwrite(io.i(t), sizeof(int8_t), depth, fp);
    } else {
      fwrite(io.f(t), sizeof(float), depth, fp);
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 4) {
    fprintf(stderr,
            "Usage: %s <traineddata> <image_path> <out_prefix> [--no-invert]\n",
            argv[0]);
    return 2;
  }
  const char *traineddata_path = argv[1];
  const char *image_path = argv[2];
  const char *out_prefix = argv[3];
  float invert_threshold = 0.7f;
  for (int i = 4; i < argc; ++i) {
    if (strcmp(argv[i], "--no-invert") == 0) {
      invert_threshold = 0.0f;
    }
  }

  TessdataManager mgr;
  if (!mgr.Init(traineddata_path)) {
    fprintf(stderr, "Failed to load traineddata: %s\n", traineddata_path);
    return 1;
  }

  LSTMRecognizer rec;
  // Pass empty lang so dictionary is skipped (pure Phase 1 LSTM comparison).
  if (!rec.Load(nullptr, "", &mgr)) {
    fprintf(stderr, "Failed to load LSTMRecognizer from %s\n", traineddata_path);
    return 1;
  }

  Pix *raw_pix = pixRead(image_path);
  if (!raw_pix) {
    fprintf(stderr, "Failed to read image: %s\n", image_path);
    return 1;
  }
  Pix *gray_pix = pixGetDepth(raw_pix) == 8 ? pixClone(raw_pix) : pixConvertTo8(raw_pix, 0);
  pixDestroy(&raw_pix);

  // Build ImageData with the whole image (matches PSM_RAW_LINE).
  ImageData img_data(false, Image(gray_pix));
  // Note: ImageData took ownership of gray_pix via Image(gray_pix) or cloned it depending on build.

  float scale_factor = 1.0f;
  NetworkIO inputs;
  NetworkIO outputs;
  if (!rec.RecognizeLine(img_data, invert_threshold, false, true, false, &scale_factor, &inputs,
                         &outputs)) {
    fprintf(stderr, "RecognizeLine failed\n");
    return 1;
  }

  // Dump preprocessed input tensor and final softmax output tensor as raw binary.
  std::string in_path = std::string(out_prefix) + ".input.bin";
  std::string out_path = std::string(out_prefix) + ".output.bin";
  std::string meta_path = std::string(out_prefix) + ".meta.txt";

  FILE *fin = fopen(in_path.c_str(), "wb");
  WriteNetworkIO(fin, inputs);
  fclose(fin);

  FILE *fout = fopen(out_path.c_str(), "wb");
  WriteNetworkIO(fout, outputs);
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
  fprintf(fmeta, "network_str=%s\n", rec.GetNetwork());
  fprintf(fmeta, "is_int_mode=%d\n", rec.IsIntMode() ? 1 : 0);
  fprintf(fmeta, "int_input=%d\n", rec.IntInput() ? 1 : 0);
  fprintf(fmeta, "num_inputs=%d\n", rec.NumInputs());
  fprintf(fmeta, "num_outputs=%d\n", rec.NumOutputs());
  fprintf(fmeta, "null_char=%d\n", rec.null_char());
  fprintf(fmeta, "scale_factor=%.9g\n", scale_factor);
  fprintf(fmeta, "input_shape=%dx%dx%dx%d\n", inputs.stride_map().Size(FD_BATCH),
          inputs.stride_map().Size(FD_HEIGHT), inputs.stride_map().Size(FD_WIDTH),
          inputs.NumFeatures());
  fprintf(fmeta, "output_shape=%dx%d\n", outputs.Width(), outputs.NumFeatures());
  fprintf(fmeta, "greedy_text=%s\n", decoded_greedy.c_str());
  fprintf(fmeta, "rec_text=%s\n", decoded_rec.c_str());
  fclose(fmeta);

  printf("%s\n", decoded_greedy.c_str());
  return 0;
}
