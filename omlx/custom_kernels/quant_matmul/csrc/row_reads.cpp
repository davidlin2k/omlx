// SPDX-License-Identifier: Apache-2.0
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace nb = nanobind;
namespace mx = mlx::core;

namespace omlx::row_reads {
namespace {

constexpr size_t kWorkers = 4;

struct Table {
  int fd;
  std::vector<int64_t> offsets;
  size_t bytes;

  Table(int file, std::vector<int64_t> offsets, size_t bytes)
      : fd(::dup(file)), offsets(std::move(offsets)), bytes(bytes) {
    if (fd < 0) {
      throw std::runtime_error("[read_rows] The file is closed.");
    }
  }
  ~Table() {
    ::close(fd);
  }
  Table(const Table&) = delete;

  void advise(size_t row) const {
    radvisory range{offsets[row], static_cast<int>(bytes)};
    ::fcntl(fd, F_RDADVISE, &range);
  }
  bool read(size_t row, char* rows) const {
    for (size_t got = 0; got < bytes;) {
      const auto n = ::pread(fd, rows + row * bytes + got, bytes - got, offsets[row] + got);
      if (n > 0) {
        got += n;
      } else if (n == 0 || errno != EINTR) {
        return false;
      }
    }
    return true;
  }
};

class ReadRows : public mx::Primitive {
 public:
  ReadRows(mx::Stream stream, std::vector<std::shared_ptr<Table>> tables)
      : Primitive(stream), tables_(std::move(tables)) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>& outputs) override {
    std::vector<std::shared_ptr<mx::array::Data>> kept;
    std::vector<char*> to;
    for (auto& out : outputs) {
      out.set_data(mx::allocator::malloc(out.nbytes()));
      kept.push_back(out.data_shared_ptr());
      to.push_back(out.data<char>());
    }
    // mlx: a CPU task does not keep its outputs alive once the caller drops them.
    mx::cpu::get_command_encoder(stream()).dispatch([tables = tables_, kept, to]() {
      const auto* t = &tables;
      const auto* rows = &to;
      std::atomic<bool> failed{false};
      auto* bad = &failed;
      dispatch_apply(
          kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t worker) {
            for (const auto& table : *t) {
              for (size_t row = worker; row < table->offsets.size(); row += kWorkers) {
                table->advise(row);
              }
            }
            for (size_t i = 0; i < t->size(); ++i) {
              for (size_t row = worker; row < (*t)[i]->offsets.size(); row += kWorkers) {
                if (!(*t)[i]->read(row, (*rows)[i])) {
                  bad->store(true);
                }
              }
            }
          });
      if (failed) {
        throw std::runtime_error("[read_rows] Cannot read the n-gram table's file.");
      }
    });
  }
  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("[read_rows] Only runs on a CPU stream.");
  }
  const char* name() const override {
    return "ReadRows";
  }

 private:
  std::vector<std::shared_ptr<Table>> tables_;
};

// An Apple SSD serves about 230K random reads a second and 14 GB/s, so reading
// through a hole costs less than a second read until the hole reaches 64 KiB.
constexpr int64_t kMaxGap = 64 * 1024;
constexpr int64_t kMaxRead = 1024 * 1024;
constexpr size_t kReaders = 16;

struct Column {
  int fd;
  int64_t base;
  // Bytes of each field of a row. Every field gets an output of its own.
  std::vector<int64_t> fields;
  int64_t bytes;
};

// One positional read of sorted rows [first, last) of a column.
struct Read {
  uint32_t column;
  uint32_t first;
  uint32_t last;
};

struct Lookup {
  int64_t row;
  uint32_t position;
};

std::vector<mx::array>
read_columns(const std::vector<Column>& columns, const int64_t* rows, size_t count) {
  std::vector<Lookup> lookups(count);
  for (size_t i = 0; i < count; ++i) {
    lookups[i] = {rows[i], static_cast<uint32_t>(i)};
  }
  std::sort(lookups.begin(), lookups.end(), [](const Lookup& a, const Lookup& b) {
    return a.row < b.row;
  });

  std::vector<Read> reads;
  std::vector<mx::array> outputs;
  std::vector<std::vector<char*>> to(columns.size());
  for (uint32_t c = 0; c < columns.size(); ++c) {
    const int64_t bytes = columns[c].bytes;
    for (uint32_t first = 0, i = 1; first < count; ++i) {
      if (i == count || (lookups[i].row - lookups[i - 1].row - 1) * bytes > kMaxGap ||
          (lookups[i].row - lookups[first].row + 1) * bytes > kMaxRead) {
        reads.push_back({c, first, i});
        first = i;
      }
    }
    for (const int64_t field : columns[c].fields) {
      outputs.emplace_back(
          mx::allocator::malloc(count * field),
          mx::Shape{static_cast<int>(count), static_cast<int>(field)},
          mx::uint8);
      to[c].push_back(outputs.back().data<char>());
    }
  }

  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  auto* next_read = &next;
  auto* bad = &failed;
  const auto* all_reads = &reads;
  const auto* sorted = &lookups;
  const auto* cols = &columns;
  const auto* targets = &to;
  dispatch_apply(
      kReaders, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t) {
        std::vector<char> buffer(kMaxRead);
        for (size_t r; (r = next_read->fetch_add(1)) < all_reads->size() && !bad->load();) {
          const Read& read = (*all_reads)[r];
          const Column& column = (*cols)[read.column];
          const int64_t start = (*sorted)[read.first].row;
          const int64_t length = ((*sorted)[read.last - 1].row - start + 1) * column.bytes;
          for (int64_t got = 0; got < length;) {
            const auto n = ::pread(
                column.fd,
                buffer.data() + got,
                length - got,
                column.base + start * column.bytes + got);
            if (n > 0) {
              got += n;
            } else if (n == 0 || errno != EINTR) {
              bad->store(true);
              return;
            }
          }
          for (uint32_t i = read.first; i < read.last; ++i) {
            const Lookup& lookup = (*sorted)[i];
            const char* from = buffer.data() + (lookup.row - start) * column.bytes;
            for (size_t f = 0; f < column.fields.size(); ++f) {
              const int64_t field = column.fields[f];
              std::memcpy((*targets)[read.column][f] + lookup.position * field, from, field);
              from += field;
            }
          }
        }
      });
  if (failed) {
    throw std::runtime_error("[read_columns] Cannot read the n-gram table's file.");
  }
  return outputs;
}

}

void register_bindings(nb::module_& m) {
  m.def(
      "read_rows",
      [](std::vector<std::tuple<int, std::vector<int64_t>, int>> parts) {
        std::vector<mx::Shape> shapes;
        std::vector<std::shared_ptr<Table>> tables;
        for (auto& [fd, offsets, row_bytes] : parts) {
          shapes.push_back({static_cast<int>(offsets.size()), row_bytes});
          tables.push_back(std::make_shared<Table>(fd, std::move(offsets), row_bytes));
        }
        const std::vector<mx::Dtype> dtypes(shapes.size(), mx::uint8);
        const auto stream = mx::default_stream(mx::Device::cpu);
        return mx::array::make_arrays(
            shapes, dtypes, std::make_shared<ReadRows>(stream, std::move(tables)), {});
      },
      nb::arg("parts"),
      "Lazy uint8 rows [len(offsets), row_bytes] for each part (fd, offsets, row_bytes), all "
      "read in parallel when they are evaluated.");
  m.def(
      "read_columns",
      [](std::vector<std::tuple<int, int64_t, std::vector<int64_t>>> parts,
         nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> rows) {
        std::vector<Column> columns;
        for (auto& [fd, base, fields] : parts) {
          const int64_t bytes = std::accumulate(fields.begin(), fields.end(), int64_t{0});
          columns.push_back({fd, base, std::move(fields), bytes});
        }
        nb::gil_scoped_release release;
        return read_columns(columns, rows.data(), rows.shape(0));
      },
      nb::arg("parts"),
      nb::arg("rows"),
      "uint8 rows [len(rows), bytes] of each field of each column (fd, file offset, bytes of "
      "the fields of a row), in input order. Reads without the GIL and returns when every row "
      "is there.");
}

}
