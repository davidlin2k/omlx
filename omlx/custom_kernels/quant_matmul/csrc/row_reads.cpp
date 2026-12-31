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
#include <thread>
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

// M5 Ultra: about 230K random reads a second and 14 GB/s, so reading through a
// hole costs less than a second read until the hole reaches 64 KiB.
constexpr int64_t kMaxGap = 64 * 1024;
constexpr int64_t kMaxRead = 1024 * 1024;
constexpr size_t kReaders = 16;

void read_wide(int fd, int64_t base, const int64_t* rows, size_t count, size_t bytes, char* out) {
  std::vector<uint32_t> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return rows[a] < rows[b]; });
  const auto sorted = [&](size_t i) { return rows[order[i]] * static_cast<int64_t>(bytes); };
  // The first sorted row of each read, and the end.
  std::vector<size_t> cuts{0};
  for (size_t i = 1; i < count; ++i) {
    if (sorted(i) - sorted(i - 1) > kMaxGap || sorted(i) - sorted(cuts.back()) >= kMaxRead) {
      cuts.push_back(i);
    }
  }
  cuts.push_back(count);

  std::atomic<size_t> next{0};
  std::atomic<bool> failed{false};
  const auto work = [&] {
    std::vector<char> buffer(kMaxRead + bytes);
    for (size_t r; (r = next.fetch_add(1)) + 1 < cuts.size() && !failed;) {
      const size_t first = cuts[r], last = cuts[r + 1];
      const int64_t start = rows[order[first]];
      const size_t length = (rows[order[last - 1]] - start + 1) * bytes;
      for (size_t got = 0; got < length;) {
        const auto n = ::pread(fd, buffer.data() + got, length - got, base + start * bytes + got);
        if (n > 0) {
          got += n;
        } else if (n == 0 || errno != EINTR) {
          failed = true;
          return;
        }
      }
      for (size_t i = first; i < last; ++i) {
        std::memcpy(out + order[i] * bytes, buffer.data() + (rows[order[i]] - start) * bytes, bytes);
      }
    }
  };
  // Not dispatch_apply, which runs no more readers than the Mac has CPU cores.
  std::vector<std::thread> readers;
  for (size_t i = 1; i < std::min(kReaders, cuts.size() - 1); ++i) {
    readers.emplace_back(work);
  }
  work();
  for (auto& reader : readers) {
    reader.join();
  }
  if (failed) {
    throw std::runtime_error("[read_wide] Cannot read the n-gram table's file.");
  }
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
      "read_wide",
      [](int fd,
         int64_t base,
         nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> rows,
         nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
        if (out.shape(0) != rows.shape(0)) {
          throw std::invalid_argument("[read_wide] out needs one row for each of rows.");
        }
        nb::gil_scoped_release release;
        read_wide(
            fd, base, rows.data(), rows.shape(0), out.shape(1), reinterpret_cast<char*>(out.data()));
      },
      nb::arg("fd"),
      nb::arg("base"),
      nb::arg("rows"),
      nb::arg("out").noconvert(),
      "Fill out [len(rows), row_bytes] with the rows of the table at file offset base, without "
      "the GIL.");
}

}
