// Which entries of the word table "English and code only" leaves out: words written in another script.
// Anything unclear is kept: digits, symbols, emoji, Latin letters with accents, stray bytes of a character.
#pragma once
#include <cstddef>
#include <cstdint>

namespace ate {

// Code points of scripts other than Latin.
inline bool other_script(uint32_t c) {
  static const uint32_t range[][2] = {
      {0x0370, 0x052F},  {0x0530, 0x08FF},   // Greek, Cyrillic, Armenian, Hebrew, Arabic and neighbours
      {0x0900, 0x11FF},  {0x1200, 0x1AAF},   // Indian, Thai, Tibetan, Myanmar, Georgian, Ethiopic, Khmer and others
      {0x1B00, 0x1CBF},  {0x1F00, 0x1FFF},   // more Indian and Indonesian scripts, accented Greek
      {0x2D00, 0x2DFF},  {0x3040, 0x31FF},   // Georgian and Ethiopic extras, Japanese kana, Korean letters
      {0x3400, 0x4DBF},  {0x4E00, 0x9FFF},   // Chinese characters
      {0xA000, 0xABFF},  {0xAC00, 0xD7FF},   // Yi, Vai and others, Korean
      {0xF900, 0xFAFF},  {0xFB1D, 0xFDFF},   // Chinese, Hebrew and Arabic variant forms
      {0xFE70, 0xFEFC},  {0xFF66, 0xFFDC},
      {0x10000, 0x1CFFF}, {0x1E000, 0x1EFFF}, {0x20000, 0x3FFFF}};
  for (const auto & r : range) {
    if (c >= r[0] && c <= r[1]) return true;
  }
  return false;
}

// s holds the bytes a token prints, which may begin or end in the middle of a character.
inline bool row_filter_skips(const char * s, size_t n) {
  const uint8_t * p = (const uint8_t *) s;
  size_t i = 0;
  while (i < n && (p[i] & 0xC0) == 0x80) ++i;  // the end of a character begun in the previous token
  size_t n_letter = 0, n_other = 0, n_greek = 0;
  while (i < n) {
    const uint8_t lead = p[i];
    const size_t len = lead < 0x80 ? 1 : (lead & 0xE0) == 0xC0 ? 2 : (lead & 0xF0) == 0xE0 ? 3 : (lead & 0xF8) == 0xF0 ? 4 : 1;
    if (i + len > n) {
      // a character cut off at the end: its first byte already tells the script for most of them
      if (n_other == 0 && ((lead >= 0xE3 && lead <= 0xED) || (lead >= 0xD0 && lead <= 0xD3) ||
                           (lead >= 0xD6 && lead <= 0xDF) || lead == 0xE0)) {
        return true;
      }
      break;
    }
    uint32_t c = len == 1 ? lead : lead & (0x7F >> len);
    for (size_t k = 1; k < len; ++k) c = (c << 6) | (p[i + k] & 0x3F);
    // spaces, digits and punctuation beside a letter do not count as letters
    if (c >= 0x80 || ((c | 0x20) >= 'a' && (c | 0x20) <= 'z')) ++n_letter;
    if (other_script(c)) {
      ++n_other;
      if (c >= 0x0370 && c <= 0x03FF) ++n_greek;
    }
    i += len;
  }
  if (n_other == 1 && n_greek == 1 && n_letter == 1) return false;  // a single Greek letter, as used in maths
  return n_other > 0;
}

}  // namespace ate
