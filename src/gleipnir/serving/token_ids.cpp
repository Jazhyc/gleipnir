// A JSON array of token ids to int32, without an object per number.
// Built by `python -m gleipnir.serving.token_ids`.
#include <cstddef>
#include <cstdint>

static inline bool space(char c) {
  return c == ' ' || c == '\n' || c == '\t' || c == '\r';
}
static inline unsigned digit(char c) { return static_cast<unsigned>(c) - '0'; }

// Returns the number of ids, or -1 for anything but a JSON array of one or more
// integers in [0, 2^31): the caller then uses the general parser. `out` must
// hold `size / 2` ids, the most such an array can have.
extern "C" long gleipnir_parse_ids(const char *p, size_t size, int32_t *out) {
  const char *const end = p + size;
  int32_t *const first = out;
  if (p == end || *p++ != '[') return -1;
  for (;;) {
    while (p < end && space(*p)) ++p;
    if (p == end || digit(*p) > 9) return -1;
    uint64_t value = digit(*p++);
    if (value == 0 && p < end && digit(*p) <= 9) return -1;  // leading zero
    while (p < end && digit(*p) <= 9) {
      value = value * 10 + digit(*p++);
      if (value > INT32_MAX) return -1;
    }
    *out++ = static_cast<int32_t>(value);
    while (p < end && space(*p)) ++p;
    if (p == end) return -1;
    if (*p == ',') {
      ++p;
    } else {
      return *p == ']' && p + 1 == end ? out - first : -1;
    }
  }
}
