/* LoMa-B64 (Nordstrom, Edstedt et al., 2026) with ONNX Runtime, behind plain C. A failure puts a text into err (256 bytes). */
#ifdef __cplusplus
extern "C" {
#endif
typedef struct loma loma;
/* points: at most 1024. find_side: longer side of the photo for finding points. describe_side: side of the square photo for describing them. w, h: the photos' size. */
loma* loma_new(const char* find_file, const char* describe_file, const char* match_file, int points, int find_side, int describe_side, int w, int h, int threads, int core_ml, char* err);
/* a, b: red, green, blue bytes. out: room for 4 * 1024 numbers, xa ya xb yb, first pixel's centre at 0. Returns the number of matches, or -1. */
int loma_match(loma*, const unsigned char* a, const unsigned char* b, float* out, char* err);
void loma_free(loma*);
#ifdef __cplusplus
}
#endif
