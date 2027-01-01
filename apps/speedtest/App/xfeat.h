/* XFeat with ONNX Runtime, behind plain C so that Swift can call it. A failure puts a text into err (256 bytes). */
#ifdef __cplusplus
extern "C" {
#endif
typedef struct xfeat xfeat;
/* matcher_kind: 0 nearest neighbours, 1 LighterGlue with any number of points, 2 LighterGlue with exactly `points`. threads 0: as ONNX Runtime likes. */
xfeat* xfeat_new(const char* find_file, const char* match_file, int matcher_kind, int points, int threads, int find_with_core_ml, int match_with_core_ml, char* err);
/* a, b: mean of red, green and blue, 0..255, w x h, which must be the size the find_file was made for. out: room for 4 * 4096 numbers, xa ya xb yb. Returns the number of matches, or -1. */
int xfeat_match(xfeat*, const float* a, const float* b, int w, int h, float* out, char* err);
void xfeat_free(xfeat*);
#ifdef __cplusplus
}
#endif
