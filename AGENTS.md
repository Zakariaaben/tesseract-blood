# Agent Conventions for `tesseract-blood`

Read this file and `PLAN.md` before making changes.

## Hard Rules

1. **Pure Blood only:** No Blood package or binary may link C++ Tesseract, Leptonica, or any external C OCR/imaging library. C++ Tesseract (`~/dev/references/tesseract`) and Leptonica (`~/dev/references/leptonica`) are read-only references.
2. **Pinned toolchain:** This workspace pins Blood `0.0.24` in `workspace.blood`. Never run `blood toolchain default` or touch `~/.blood` global settings.
3. **Stay in repo:** Only edit files inside your assigned workspace/worktree. Never modify `~/Work`, `~/dev/references`, or system directories. Never install system packages.
4. **No shortcuts:** No stubs, no `TODO`/`FIXME`, no hardcoded test outputs, no weakened assertions. If something is unfinished or blocked, report it clearly.
5. **No delegation from workers:** Worker agents complete their assigned slice themselves and do not spawn subagents.
6. **Memory & disk limits:** Run heavy Blood builds/tests under a 6 GB cap:
   ```sh
   systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 blood test ...
   ```
   Do not run multiple heavy `blood test`/`blood build` commands concurrently. Check `df -h ~` if creating build artifacts; stop and report if free disk falls below 15 GB.
7. **Local commits only:** Never push to a remote or open upstream issues/PRs.

## Writing Idiomatic Blood (`0.0.24`)

Consult `blood guide` / `blood guide std` / `blood guide style` / `blood guide naming` / `blood guide traps` when unsure.

- **Structure & naming:**
  - `namespace tess.<pkg>` matches `pkg/tess/<pkg>` (`Package { name: "tess.<pkg>" }`).
  - Keep library packages pure (`caps: []`). Only `apps/*` or explicit I/O adapters declare `.Fs`/`.Env`/`.Stdio`.
  - Mark every exported item and struct field `pub`, every internal item/field `priv`. Do not leave new declarations bare.
  - Note: `priv fn Type.method(...)` is file-private; use free `priv fn helper(...)` when sibling files in the same package/namespace need it.
  - Follow `blood guide naming` (`blood-lint.json` enables `{"lexicon": true}`): no package-name stutter (`tess.data.parse`, not `tess.data.parse_tessdata`), `Type.new`/`with_capacity`/`from_*`, `as_`/`to_`/`into_`, `is_`/`has_`.
  - Use `//` and `///` comments only (`/* */` is rejected by Blood). Omit trailing `;`.
- **Syntax & types:**
  - `let x = 0` is mutable by default (never write `let mut`).
  - Parameters borrow by default; mark mutations `mut` and transfers `move` at both definition and call site (`f(mut x)`, `f(move x)` — dot-call receivers add `mut` automatically).
  - `@derive(Copy, Eq)` on small value structs/enums. Never write `@derive(Clone)` or `impl std.Clone` (structural).
  - Use `.Some(v)`, `.None`, `.Ok(v)`, `.Err(e)`, `if x is .Some(v)`, `let .Some(v) = x else { ... }`, `loop (i = 0) { ... continue(i + 1) }`, `xs.len()`, `x.to_u64()` (no `as`).
  - Brace closures: `xs.sort_by { a, b => ... }`; parenthesize closures inside `if`/`while`/`for` headers.
  - Checked arithmetic is on by default in dev and release. Put `@overflow(wrap)` only on small functions that genuinely require wrapping math (e.g., `TRand` LCG, bit-mixing).
- **Zero-RC ownership & performance:**
  - Prefer `v[i]` or `v.get_view(i)` over `v.get(i)` (which clones).
  - Prefer `m.get_view(k)` over `m.get(k)` (which clones).
  - Reuse scratch `Vec<f32>` / `Vec<i8>` / `std.bytes.Bytes` buffers via `.clear()` in hot loops rather than reallocating per timestep.
  - Note: avoid `str.clear()` in pure code/tests (it taints test purity); use fresh `""` or `std.bytes.Bytes.clear()`.
  - Use `std.simd` (`i8x16.sdot`, `f32x8`) for matrix-vector kernels, and pair every tuned SIMD kernel with a scalar reference and equivalence test (see `blood guide style` "Tuned kernels").
- **Errors:**
  - Define typed `pub enum Error` (or `pub struct ...Error`) per package with contextual fields.
  - Propagate with `?` and `fails { Error }`. Never silently swallow failures (`catch { _ => () }`).
- **Tests:**
  - Put unit tests in `*_tests.blood` beside implementation files.
  - Every `test "..." { ... }` must contain `assert` or call a helper prefixed `assert_`/`check_`/`expect_`/`verify_`.
  - Test both happy paths and corrupt/truncated/malformed inputs (bounds checks, overflow guards, endian swapping).

## Compiler Bugs

Blood is pre-alpha. If you hit a compiler bug or ICE:
1. Reduce it to a minimal standalone reproducer.
2. Document it in `docs/compiler-bugs.md` (Blood version `0.0.24`, reproducer, observed diagnostic/crash, workaround used).
3. Implement a clean workaround and continue. Never open upstream issues without user approval.

## Verification Before Commit

Ensure `blood` is on `PATH` (`export PATH="$HOME/.blood/bin:$PATH"` — `workspace.blood` automatically selects pinned toolchain `0.0.24`). Before committing any slice, run all three gates on your worktree under the 6 GB memory limit:

```sh
export PATH="$HOME/.blood/bin:$PATH"
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 blood check
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 blood lint
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 blood test
```

Blood `0.0.24` lint & syntax reminders verified on this repo:
- Use `provide { std.sys.Host } { ... }` (not `provide { std.sys.Fs }`) in tests that need `test_caps: [.Fs]`.
- Test error paths with `let res = try foo(); assert res is .Err(.Variant { .. })` (not `catch { _ => false }`, which triggers `silent_catch`).
- Do not abbreviate public parameter names like `cfg` (`banned_knob_name` expects `config`).
- Avoid `read_u16`/`read_u32`/`read_u64` without `_le`/`_be`/`_native` suffix (`endian_suffix_missing`); `tess.data.Reader` uses `next_u32`, `next_f64`, etc.

Keep commits small with plain-English messages summarizing what works and what was verified.
