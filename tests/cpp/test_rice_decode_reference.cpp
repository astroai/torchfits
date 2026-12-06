// The vendored RICE_1 decoders must behave exactly like CFITSIO's own.
//
// extern/patches/cfitsio-4.7.0-ricecomp-word-decode.patch gives ricecomp.c
// word-wise decoders (built with GCC and Clang) that read the bit stream
// through a 64-bit register instead of one byte at a time. This check runs
// them against a copy of the byte-wise decoders they replace (cfitsio-4.7.0
// with ricecomp-input-bounds, which the patch keeps for other compilers) on
//   * valid streams from fits_rcomp*: nine pixel distributions (constant,
//     noise of several widths, full range, extremes, ramps, cosmic-ray
//     spikes that need codes longer than 57 bits) at 0-4097 pixels and six
//     block sizes, for 8-, 16- and 32-bit pixels,
//   * every prefix of them (truncated tiles) and trailing junk bytes,
//   * random, sparse and dense corrupt streams, block sizes 0 and -1,
//   * long runs of zero bits,
// and requires, call by call: the same return code, the same CFITSIO error
// messages, the same output buffer (pixels written before a failure
// included), the input unchanged, and the source pixels back from every
// valid stream.
//
// The copy differs from CFITSIO's text only where that is undefined
// behaviour in C++ (a shift into or past the sign bit, a shift by 32 of a
// value that is always 0 there), in forms that give the same results.
// Its pytest driver is tests/test_core_library.py::test_rice_decoders_match_cfitsio.
//
// Exit status: 0 if every check passed, 1 otherwise.

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fitsio.h>

extern "C" {
int fits_rcomp(int a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_short(short a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rcomp_byte(signed char a[], int nx, unsigned char* c, int clen, int nblock);
int fits_rdecomp(unsigned char* c, int clen, unsigned int array[], int nx, int nblock);
int fits_rdecomp_short(unsigned char* c, int clen, unsigned short array[], int nx, int nblock);
int fits_rdecomp_byte(unsigned char* c, int clen, unsigned char array[], int nx, int nblock);
}

namespace {

// ---- reference: CFITSIO 4.7.0's byte-wise decoders (with input bounds) ----

const int nonzero_count[256] = {
0,
1,
2, 2,
3, 3, 3, 3,
4, 4, 4, 4, 4, 4, 4, 4,
5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8};

inline unsigned int safe_read_byte(unsigned char **c, unsigned char *cend)
{
   if (*c >= cend) {
      ffpmsg("decompression error: buffer overrun");
      return UINT_MAX;
   }
      return *(*c)++;
}
static int ref_rdecomp (unsigned char *c,		/* input buffer			*/
	     int clen,			/* length of input		*/
	     unsigned int array[],	/* output array			*/
	     int nx,			/* number of output pixels	*/
	     int nblock)		/* coding block size		*/
{
/* int bsize;  */
int i, k, imax;
int nbits, nzero, fs;
unsigned char *cend, bytevalue;
unsigned int b, btst, diff, lastpix;
int fsmax, fsbits, bbits;


   /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */
/*    bsize = 4; */

/*    nblock = 32; now an input parameter */
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

/*
    switch (bsize) {
    case 1:
	fsbits = 3;
	fsmax = 6;
	break;
    case 2:
	fsbits = 4;
	fsmax = 14;
	break;
    case 4:
	fsbits = 5;
	fsmax = 25;
	break;
    default:
        ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
	return 1;
    }
*/

    /* move out of switch block, to tweak performance */
    fsbits = 5;
    fsmax = 25;

    bbits = 1<<fsbits;

    /*
     * Decode in blocks of nblock pixels
     */

    /* first 4 bytes of input buffer contain the value of the first */
    /* 4 byte integer value, without any encoding */

    if (clen < 4)
    {
       ffpmsg("decompression error: input buffer not properly allocated");
       return 1;
    }
    lastpix = 0;
    bytevalue = c[0];
    lastpix = lastpix | ((unsigned int)bytevalue<<24);
    bytevalue = c[1];
    lastpix = lastpix | ((unsigned int)bytevalue<<16);
    bytevalue = c[2];
    lastpix = lastpix | ((unsigned int)bytevalue<<8);
    bytevalue = c[3];
    lastpix = lastpix | bytevalue;

    c += 4;
    cend = c + clen - 4;

    b = safe_read_byte(&c, cend); /* bit buffer    */
    if (b == UINT_MAX)
       return 1;
    nbits = 8;		    /* number of bits remaining in b	*/
    for (i = 0; i<nx; ) {
	/* get the FS value from first fsbits */
	nbits -= fsbits;
	while (nbits < 0) {
            btst = safe_read_byte(&c, cend);
            if (btst == UINT_MAX)  return 1;
	    b = (b<<8) | btst;
	    nbits += 8;
	}
	fs = (b >> nbits) - 1;

	b &= (1<<nbits)-1;
	/* loop over the next block */
	imax = i + nblock;
	if (imax > nx) imax = nx;
	if (fs<0) {
	    /* low-entropy case, all zero differences */
	    for ( ; i<imax; i++) array[i] = lastpix;
	} else if (fs==fsmax) {
	    /* high-entropy case, directly coded pixel values */
	    for ( ; i<imax; i++) {
		k = bbits - nbits;
		diff = k < 32 ? b<<k : 0;
		for (k -= 8; k >= 0; k -= 8) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b<<k;
		}
		if (nbits>0) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b>>(-k);
		    b &= (1<<nbits)-1;
		} else {
		    b = 0;
		}
		/*
		 * undo mapping and differencing
		 * Note that some of these operations will overflow the
		 * unsigned int arithmetic -- that's OK, it all works
		 * out to give the right answers in the output file.
		 */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	} else {
	    /* normal case, Rice coding */
	    for ( ; i<imax; i++) {
		/* count number of leading zeros */
		while (b == 0) {
		    nbits += 8;
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		}
		nzero = nbits - nonzero_count[b];
		nbits -= nzero+1;
		/* flip the leading one-bit */
		b ^= 1<<nbits;
		/* get the FS trailing bits */
		nbits -= fs;
		while (nbits < 0) {
                    btst = safe_read_byte(&c, cend);
                    if (btst == UINT_MAX)  return 1;
		    b = (b<<8) | btst;
		    nbits += 8;
		}
		diff = ((unsigned int)nzero<<fs) | (b>>nbits);
		b &= (1<<nbits)-1;

		/* undo mapping and differencing */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	}
	if (c > cend) {
            ffpmsg("decompression error: hit end of compressed byte stream");
	    return 1;
	}
    }
    if (c < cend) {
        ffpmsg("decompression warning: unused bytes at end of compressed buffer");
    }
    return 0;
}
/*---------------------------------------------------------------------------*/
/* this routine used to be called 'rdecomp'  (WDP)  */

static int ref_rdecomp_short (unsigned char *c,		/* input buffer			*/
	     int clen,			/* length of input		*/
	     unsigned short array[],  	/* output array			*/
	     int nx,			/* number of output pixels	*/
	     int nblock)		/* coding block size		*/
{
int i, imax;
/* int bsize; */
int k;
int nbits, nzero, fs;
unsigned char *cend, bytevalue;
unsigned int b, btst, diff, lastpix;
int fsmax, fsbits, bbits;


   /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */

/*    bsize = 2; */

/*    nblock = 32; now an input parameter */
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

/*
    switch (bsize) {
    case 1:
	fsbits = 3;
	fsmax = 6;
	break;
    case 2:
	fsbits = 4;
	fsmax = 14;
	break;
    case 4:
	fsbits = 5;
	fsmax = 25;
	break;
    default:
        ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
	return 1;
    }
*/

    /* move out of switch block, to tweak performance */
    fsbits = 4;
    fsmax = 14;

    bbits = 1<<fsbits;

    /*
     * Decode in blocks of nblock pixels
     */

    /* first 2 bytes of input buffer contain the value of the first */
    /* 2 byte integer value, without any encoding */

    if (clen < 2)
    {
       ffpmsg("decompression error: input buffer not properly allocated");
       return 1;
    }
    lastpix = 0;
    bytevalue = c[0];
    lastpix = lastpix | ((unsigned int)bytevalue<<8);
    bytevalue = c[1];
    lastpix = lastpix | bytevalue;

    c += 2;
    cend = c + clen - 2;

    b = safe_read_byte(&c, cend);  /* bit buffer  */
    if (b == UINT_MAX)
       return 1;
    nbits = 8;		    /* number of bits remaining in b	*/
    for (i = 0; i<nx; ) {
	/* get the FS value from first fsbits */
	nbits -= fsbits;
	while (nbits < 0) {
            btst = safe_read_byte(&c, cend);
            if (btst == UINT_MAX)  return 1;
	    b = (b<<8) | btst;
	    nbits += 8;
	}
	fs = (b >> nbits) - 1;

	b &= (1<<nbits)-1;
	/* loop over the next block */
	imax = i + nblock;
	if (imax > nx) imax = nx;
	if (fs<0) {
	    /* low-entropy case, all zero differences */
	    for ( ; i<imax; i++) array[i] = lastpix;
	} else if (fs==fsmax) {
	    /* high-entropy case, directly coded pixel values */
	    for ( ; i<imax; i++) {
		k = bbits - nbits;
		diff = k < 32 ? b<<k : 0;
		for (k -= 8; k >= 0; k -= 8) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b<<k;
		}
		if (nbits>0) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b>>(-k);
		    b &= (1<<nbits)-1;
		} else {
		    b = 0;
		}

		/*
		 * undo mapping and differencing
		 * Note that some of these operations will overflow the
		 * unsigned int arithmetic -- that's OK, it all works
		 * out to give the right answers in the output file.
		 */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	} else {
	    /* normal case, Rice coding */
	    for ( ; i<imax; i++) {
		/* count number of leading zeros */
		while (b == 0) {
		    nbits += 8;
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		}
		nzero = nbits - nonzero_count[b];
		nbits -= nzero+1;
		/* flip the leading one-bit */
		b ^= 1<<nbits;
		/* get the FS trailing bits */
		nbits -= fs;
		while (nbits < 0) {
                    btst = safe_read_byte(&c, cend);
                    if (btst == UINT_MAX)  return 1;
		    b = (b<<8) | btst;
		    nbits += 8;
		}
		diff = ((unsigned int)nzero<<fs) | (b>>nbits);
		b &= (1<<nbits)-1;

		/* undo mapping and differencing */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	}
	if (c > cend) {
            ffpmsg("decompression error: hit end of compressed byte stream");
	    return 1;
	}
    }
    if (c < cend) {
        ffpmsg("decompression warning: unused bytes at end of compressed buffer");
    }
    return 0;
}
/*---------------------------------------------------------------------------*/
/* this routine used to be called 'rdecomp'  (WDP)  */

static int ref_rdecomp_byte (unsigned char *c,		/* input buffer			*/
	     int clen,			/* length of input		*/
	     unsigned char array[],  	/* output array			*/
	     int nx,			/* number of output pixels	*/
	     int nblock)		/* coding block size		*/
{
int i, imax;
/* int bsize; */
int k;
int nbits, nzero, fs;
unsigned char *cend;
unsigned int b, btst, diff, lastpix;
int fsmax, fsbits, bbits;


   /*
     * Original size of each pixel (bsize, bytes) and coding block
     * size (nblock, pixels)
     * Could make bsize a parameter to allow more efficient
     * compression of short & byte images.
     */

/*    bsize = 1; */

/*    nblock = 32; now an input parameter */
    /*
     * From bsize derive:
     * FSBITS = # bits required to store FS
     * FSMAX = maximum value for FS
     * BBITS = bits/pixel for direct coding
     */

/*
    switch (bsize) {
    case 1:
	fsbits = 3;
	fsmax = 6;
	break;
    case 2:
	fsbits = 4;
	fsmax = 14;
	break;
    case 4:
	fsbits = 5;
	fsmax = 25;
	break;
    default:
        ffpmsg("rdecomp: bsize must be 1, 2, or 4 bytes");
	return 1;
    }
*/

    /* move out of switch block, to tweak performance */
    fsbits = 3;
    fsmax = 6;

    bbits = 1<<fsbits;

    /*
     * Decode in blocks of nblock pixels
     */

    /* first byte of input buffer contain the value of the first */
    /* byte integer value, without any encoding */

    if (clen < 1)
    {
       ffpmsg("decompression error: input buffer not properly allocated");
       return 1;
    }
    lastpix = c[0];
    c += 1;
    cend = c + clen - 1;

    b = safe_read_byte(&c, cend); /* bit buffer    */
    if (b == UINT_MAX)
       return 1;
    nbits = 8;		    /* number of bits remaining in b	*/
    for (i = 0; i<nx; ) {
	/* get the FS value from first fsbits */
	nbits -= fsbits;
	while (nbits < 0) {
            btst = safe_read_byte(&c, cend);
            if (btst == UINT_MAX)  return 1;
	    b = (b<<8) | btst;
	    nbits += 8;
	}
	fs = (b >> nbits) - 1;

	b &= (1<<nbits)-1;
	/* loop over the next block */
	imax = i + nblock;
	if (imax > nx) imax = nx;
	if (fs<0) {
	    /* low-entropy case, all zero differences */
	    for ( ; i<imax; i++) array[i] = lastpix;
	} else if (fs==fsmax) {
	    /* high-entropy case, directly coded pixel values */
	    for ( ; i<imax; i++) {
		k = bbits - nbits;
		diff = k < 32 ? b<<k : 0;
		for (k -= 8; k >= 0; k -= 8) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b<<k;
		}
		if (nbits>0) {
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		    diff |= b>>(-k);
		    b &= (1<<nbits)-1;
		} else {
		    b = 0;
		}

		/*
		 * undo mapping and differencing
		 * Note that some of these operations will overflow the
		 * unsigned int arithmetic -- that's OK, it all works
		 * out to give the right answers in the output file.
		 */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	} else {
	    /* normal case, Rice coding */
	    for ( ; i<imax; i++) {
		/* count number of leading zeros */
		while (b == 0) {
		    nbits += 8;
		    b = safe_read_byte(&c, cend);
                    if (b == UINT_MAX) return 1;
		}
		nzero = nbits - nonzero_count[b];
		nbits -= nzero+1;
		/* flip the leading one-bit */
		b ^= 1<<nbits;
		/* get the FS trailing bits */
		nbits -= fs;
		while (nbits < 0) {
                    btst = safe_read_byte(&c, cend);
                    if (btst == UINT_MAX)  return 1;
		    b = (b<<8) | btst;
		    nbits += 8;
		}
		diff = ((unsigned int)nzero<<fs) | (b>>nbits);
		b &= (1<<nbits)-1;

		/* undo mapping and differencing */
		if ((diff & 1) == 0) {
		    diff = diff>>1;
		} else {
		    diff = ~(diff>>1);
		}
		array[i] = diff+lastpix;
		lastpix = array[i];
	    }
	}
	if (c > cend) {
            ffpmsg("decompression error: hit end of compressed byte stream");
	    return 1;
	}
    }
    if (c < cend) {
        ffpmsg("decompression warning: unused bytes at end of compressed buffer");
    }
    return 0;
}

// ---- the comparison --------------------------------------------------------

uint64_t rng = 88172645463325252ULL;
uint64_t next() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

long cases = 0;
long failures = 0;

// Every CFITSIO error message queued by the last call, oldest first.
std::string drain_messages() {
    std::string out;
    char msg[FLEN_ERRMSG];
    while (ffgmsg(msg) != 0) {
        out += msg;
        out += '\n';
    }
    return out;
}

int decode(bool reference, int bsize, unsigned char* c, int clen, unsigned char* out, int nx, int nblock) {
    if (bsize == 4) {
        auto* a = reinterpret_cast<unsigned int*>(out);
        return reference ? ref_rdecomp(c, clen, a, nx, nblock) : fits_rdecomp(c, clen, a, nx, nblock);
    }
    if (bsize == 2) {
        auto* a = reinterpret_cast<unsigned short*>(out);
        return reference ? ref_rdecomp_short(c, clen, a, nx, nblock)
                         : fits_rdecomp_short(c, clen, a, nx, nblock);
    }
    return reference ? ref_rdecomp_byte(c, clen, out, nx, nblock)
                     : fits_rdecomp_byte(c, clen, out, nx, nblock);
}

// Decode c[0..clen) with both decoders at pixel size bsize; compare all.
void compare(const unsigned char* c, int clen, int nx, int nblock, int bsize, const char* what) {
    const size_t outbytes = static_cast<size_t>(nx > 0 ? nx : 0) * bsize + 8;
    std::vector<unsigned int> a_store(outbytes / 4 + 1), b_store(outbytes / 4 + 1);
    auto* a = reinterpret_cast<unsigned char*>(a_store.data());
    auto* b = reinterpret_cast<unsigned char*>(b_store.data());
    std::memset(a, 0xA5, outbytes);
    std::memset(b, 0xA5, outbytes);
    std::vector<unsigned char> ca(c, c + clen), cb(c, c + clen);
    ca.push_back(0);
    cb.push_back(0);
    ffcmsg();
    const int ra = decode(true, bsize, ca.data(), clen, a, nx, nblock);
    const std::string ma = drain_messages();
    const int rb = decode(false, bsize, cb.data(), clen, b, nx, nblock);
    const std::string mb = drain_messages();
    cases++;
    if (ra != rb || ma != mb || std::memcmp(a, b, outbytes) != 0 ||
        (clen > 0 && std::memcmp(cb.data(), c, clen) != 0)) {
        if (failures++ < 10) {
            size_t k = 0;
            while (k < outbytes && a[k] == b[k]) k++;
            std::fprintf(stderr,
                         "FAIL %s bsize=%d clen=%d nx=%d nblock=%d: rc %d/%d, messages \"%s\" / \"%s\", "
                         "first differing output byte %zu\n",
                         what, bsize, clen, nx, nblock, ra, rb, ma.c_str(), mb.c_str(), k);
        }
    }
}

int encode(const std::vector<int>& v, int bsize, int nblock, std::vector<unsigned char>& c) {
    const int nx = static_cast<int>(v.size());
    if (bsize == 4) {
        std::vector<int> t(v);
        t.push_back(0);
        return fits_rcomp(t.data(), nx, c.data(), static_cast<int>(c.size()), nblock);
    }
    if (bsize == 2) {
        std::vector<short> t(v.begin(), v.end());
        t.push_back(0);
        return fits_rcomp_short(t.data(), nx, c.data(), static_cast<int>(c.size()), nblock);
    }
    std::vector<signed char> t(v.begin(), v.end());
    t.push_back(0);
    return fits_rcomp_byte(t.data(), nx, c.data(), static_cast<int>(c.size()), nblock);
}

// Values a bsize-byte pixel holds; differences of two stay within int (the
// encoder takes them in int arithmetic).
void fill(std::vector<int>& v, int bsize, int kind) {
    const int64_t range = bsize == 4 ? (int64_t{1} << 30) - 1 : bsize == 2 ? 32767 : 127;
    const auto draw = [&] { return static_cast<int64_t>(next() % static_cast<uint64_t>(2 * range + 1)) - range; };
    const int64_t base = draw();
    for (size_t k = 0; k < v.size(); k++) {
        int64_t x;
        switch (kind) {
            case 0: x = base; break;                                                     // constant
            case 1: x = base + static_cast<int64_t>(next() % 3) - 1; break;              // tiny noise
            case 2: x = base + static_cast<int64_t>(next() % 201) - 100; break;          // small noise
            case 3: x = draw(); break;                                                   // full range
            case 4: x = ((k / 32) % 2) ? base : draw(); break;                           // alternating blocks
            case 5: x = (k % 2) ? range : -range - 1; break;                             // extremes
            case 6:                                                                      // wide noise
                x = base + (static_cast<int64_t>(next() % 2001) - 1000) * static_cast<int64_t>(next() % 50 + 1);
                break;
            case 7: x = static_cast<int64_t>(k * 37) % (range + 1); break;               // ramp
            default:                                                                     // spikes
                x = base + static_cast<int64_t>(next() % 7) - 3 +
                    ((next() % 41) == 0 ? static_cast<int64_t>(next() % static_cast<uint64_t>(range + 1)) : 0);
                break;
        }
        if (x > range) x = range;
        if (x < -range - 1) x = -range - 1;
        v[k] = static_cast<int>(x);
    }
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    static const int nblocks[] = {32, 16, 1, 7, 64, 33};
    static const int sizes[] = {0, 1, 2, 31, 32, 33, 100, 1024, 4097};
    std::vector<unsigned char> c(1 << 20);

    // Valid streams: whole, every prefix (or ~300 of them), trailing bytes.
    for (int bsize = 1; bsize <= 4; bsize *= 2)
        for (int kind = 0; kind < 9; kind++)
            for (int nx : sizes)
                for (int nblock : nblocks) {
                    std::vector<int> v(nx);
                    fill(v, bsize, kind);
                    const int n = encode(v, bsize, nblock, c);
                    if (n < 0) {
                        std::fprintf(stderr, "FAIL encode bsize=%d nx=%d kind=%d\n", bsize, nx, kind);
                        return 1;
                    }
                    compare(c.data(), n, nx, nblock, bsize, "valid");
                    const int step = n > 600 ? n / 300 : 1;
                    for (int p = 0; p < n; p += step) compare(c.data(), p, nx, nblock, bsize, "prefix");
                    for (int p = 1; p <= 3; p++) {
                        c[n + p - 1] = static_cast<unsigned char>(next());
                        compare(c.data(), n + p, nx, nblock, bsize, "trailing");
                    }
                    if (nx == 0) continue;  // no bit stream: both decoders reject it (above)
                    std::vector<unsigned int> out_store(nx + 1);
                    auto* out = reinterpret_cast<unsigned char*>(out_store.data());
                    ffcmsg();
                    int rc = decode(false, bsize, c.data(), n, out, nx, nblock);
                    drain_messages();
                    for (int k = 0; k < nx && rc == 0; k++) {
                        int64_t got;
                        if (bsize == 4) got = static_cast<int32_t>(reinterpret_cast<unsigned int*>(out)[k]);
                        else if (bsize == 2) got = static_cast<int16_t>(reinterpret_cast<unsigned short*>(out)[k]);
                        else got = static_cast<int8_t>(out[k]);
                        if (got != v[k]) rc = -1;
                    }
                    cases++;
                    if (rc != 0 && failures++ < 10)
                        std::fprintf(stderr, "FAIL round trip bsize=%d kind=%d nx=%d nblock=%d rc=%d\n",
                                     bsize, kind, nx, nblock, rc);
                }

    // Random and corrupt streams.
    for (long t = 0; t < 100000; t++) {
        const int clen = static_cast<int>(next() % 300);
        const int nx = static_cast<int>(next() % 400);
        const int nblock = (next() % 8) == 0 ? static_cast<int>(next() % 3) - 1 : nblocks[next() % 6];
        const int mode = static_cast<int>(next() % 4);
        const int bsize = 1 << (next() % 3);
        for (int k = 0; k < clen; k++) {
            const uint64_t r = next();
            c[k] = mode == 0   ? static_cast<unsigned char>(r)
                   : mode == 1 ? static_cast<unsigned char>((r % 8) ? 0 : r >> 8)
                   : mode == 2 ? static_cast<unsigned char>((r % 8) ? 0xff : r >> 8)
                               : static_cast<unsigned char>((r % 3) ? 0 : (r >> 8) % 4);
        }
        compare(c.data(), clen, nx, nblock, bsize, "random");
    }

    // An FS code, a long run of zero bits, then a one.
    for (int bsize = 1; bsize <= 4; bsize *= 2)
        for (int zeros = 0; zeros < 40; zeros++) {
            const int clen = bsize + 1 + zeros + 3;
            std::memset(c.data(), 0, clen);
            c[bsize] = 0x30;
            c[bsize + 1 + zeros] = static_cast<unsigned char>(0x80 >> (zeros % 8));
            for (int k = 0; k < 3; k++) compare(c.data(), clen - k, 4, 32, bsize, "zero run");
        }

    if (failures) {
        std::fprintf(stderr, "%ld of %ld checks failed\n", failures, cases);
        return 1;
    }
    std::printf("%ld checks: all checks passed\n", cases);
    return 0;
}
