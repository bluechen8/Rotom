"""Rotom circuit IR → HEIR MLIR emitter.

Walks a Rotom-lowered HE circuit (``circuit_ir: dict[Kernel,
LayoutCiphertexts | dict[int, HETerm]]``) and emits textual MLIR using
HEIR's ``arith.*`` + ``tensor_ext.rotate`` ops. The result is a single
``func.func @forward(...)`` whose arguments are packed ciphertext /
plaintext bundles; ``{secret.secret}`` is propagated onto encrypted inputs.

Top-level entry point
~~~~~~~~~~~~~~~~~~~~~
- ``HEIR.run()``
    Drives the whole emission:
      1. Deduplicate shared sub-expressions across kernels and resolve CS
         aliases into a list of ciphertext root terms (a shared DAG) via
         ``dagify_fhe_circuit``.
      2. ``preprocess_packing`` — evaluate every PACK / PUNCTURED_PACK /
         MASK HETerm into concrete numpy vectors (plaintext weight packing).
         These land in ``input_cache`` keyed by layout.
      3. ``preprocess_pt_compute`` — constant-fold the portion of the graph
         that is entirely plaintext, so we never emit MLIR for it.
      4. For each ciphertext root, walk ``post_order`` and dispatch each
         HETerm to its ``eval_*`` emitter, which appends MLIR lines.
      5. ``write_to_file`` — assemble constants + body, register any
         ``poly_call`` templates that were referenced, write the module to
         ``{heir_dir}/{fn}.mlir`` (where ``heir_dir`` is ``heir/{fn}`` by
         default, or ``args.output_dir`` if provided by the caller).

HE op dispatch (``eval()``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~
- ``eval_pack()`` — pack a plaintext tensor; for ``HEOp.PUNCTURED_PACK``
  also applies the per-ct zero mask at ``layout.term.cs[4]`` (conv2d
  filter). See the inline comment on ``eval_pack`` for the rationale.
- ``eval_mask()`` — ``arith.constant dense<hex>`` for a mask ciphertext.
- ``eval_const()`` — ``arith.constant dense<[layout]>`` for a broadcast
  scalar (e.g. bias).
- ``eval_add`` / ``eval_sub`` / ``eval_mul`` — ``arith.addf / subf / mulf``.
- ``eval_rot()`` — ``tensor_ext.rotate``.
- ``eval_poly_call()`` — ``func.call`` into a named polynomial-approx
  template (``silu``, ``exp``, ``rsqrt``) registered in ``write_to_file``.
- ``eval_cs()`` — ``tensor.extract_slice`` from a packed input bundle;
  handles the ZERO_MASK fallback when the term has no PACK descendant.

Base-term helpers
~~~~~~~~~~~~~~~~~
- ``get_base_term(term)`` — first PACK / PUNCTURED_PACK seen in
  ``post_order`` (used by ``eval_cs`` to find the backing tensor).
- ``get_base_term_name(base)`` — tensor name to key into ``self.inputs``.
- ``get_base_term_secret(base)`` — secret-flag of the source tensor, with
  a defensive fallback on ``base.secret`` for non-standard ``.term.cs``
  shapes.

File layout (written under ``self.heir_dir``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``self.heir_dir`` is ``heir/{fn}`` by default; pass ``args.output_dir`` to
override (e.g. from a calling frontend that manages its own per-model dir).
- ``{heir_dir}/{fn}.mlir`` — the emitted HEIR MLIR module.
- ``{heir_dir}/inputs/``   — packed plaintext-weight slot vectors that the
                             OpenFHE harness loads as raw float arrays.
                             Secret-input files are *not* written: the
                             validation runtime packs raw user inputs in
                             process via ``util.layout_util.apply_layout``
                             and encrypts the result, so secret data never
                             round-trips through disk.
- ``{heir_dir}/results/``  — only created by ``serialize_results``, which
                             is called from Rotom standalone entry points
                             (``main.py``, ``e2e.py``). cipherplan-heir's
                             flow drives emission via ``HEIR.run()`` only
                             and never produces this directory.
"""
import os
import os.path
import shutil
from pathlib import Path

import numpy as np

from ir.he import HEOp, HETerm
from util.layout_util import apply_layout, apply_punctured_layout


class _CoalescedReturnTerm:
    """Hashable placeholder for the combined multi-ct output, used as a
    unique key in `term_to_id` / `term_to_type` so the single-result
    emission path in `write_to_file()` works unchanged."""

    __slots__ = ()


class HEIR:
    """Rotom → HEIR MLIR emitter. See the module docstring for structure.

    Top-level state (populated incrementally by ``run()``):

    - ``circuit_ir``      : Rotom kernel → ciphertext-tree mapping (input).
    - ``inputs``          : dict[name → numpy] of validation-time stand-in
                            tensors. For *secret* tensors this is a
                            placeholder used only to derive bundle shape;
                            for plaintext tensors (weights/biases) it
                            carries real data that lands in ``inputs/*.npz``.
    - ``n``               : ciphertext slot count (CKKS slot dim).
    - ``env``             : secret HETerm → packed slot vector. Values are
                            placeholder-derived and never consumed
                            downstream; only ``len(input_cache[layout])``
                            (the bundle length K in ``tensor<KxNxf32>``)
                            actually matters.
    - ``pt_env``          : plaintext HETerm → packed slot vector. Real
                            values; drives ``inputs/*.npz`` emission and
                            ``preprocess_pt_compute`` constant folding.
    - ``input_cache``     : Layout → list[K] of slot vectors, one per
                            ciphertext in the bundle. Populated for every
                            PACK / PUNCTURED_PACK regardless of secrecy.
    - ``term_to_id``      : HETerm → MLIR SSA name (``%N``).
    - ``term_to_type``    : HETerm → MLIR type string.
    - ``term_to_vector``  : base-tensor HETerm → list of per-slot vectors.
                            Drives ``inputs/*.npz`` for plaintext args;
                            allocated but contents skipped for secret args.
    - ``lines``           : body MLIR lines, in emission order.
    - ``constants``       : top-of-body constant decls (rotation indices,
                            zero-pad consts).
    - ``returns``         : ordered list of root ciphertext terms for the
                            trailing ``return`` op.
    - ``poly_calls``      : set of poly-approx func names referenced
                            (``silu``, ``exp``, ``rsqrt``, ``relu``).
    - ``next_id``         : monotonic SSA counter.
    - ``fn``, ``heir_dir``: output function name and output directory root.
    """
    def __init__(self, circuit_ir, inputs, args):
        self.circuit_ir = circuit_ir
        self.inputs = inputs
        self.n = args.n
        self.env = {}
        self.pt_env = {}
        self.poly_calls = set()
        self.fn = args.fn

        # When args.output_dir is set, the caller owns the parent dir and may
        # have placed earlier-stage outputs there; only wipe Rotom-owned
        # children. Otherwise blow away the whole "heir/<fn>/" tree.
        explicit_dir = getattr(args, "output_dir", None)
        if explicit_dir is not None:
            self.heir_dir = str(explicit_dir)
            shutil.rmtree(os.path.join(self.heir_dir, "inputs"), ignore_errors=True)
            Path(self.heir_dir, f"{self.fn}.mlir").unlink(missing_ok=True)
        else:
            self.heir_dir = f"heir/{self.fn}"
            shutil.rmtree(self.heir_dir, ignore_errors=True)
        os.makedirs(f"{self.heir_dir}/inputs", exist_ok=True)

        self.input_cache = {}
        self.lines = []
        self.constants = []
        self.term_to_vector = {}
        self.term_to_id = {}
        self.term_to_type = {}
        self.term_to_secret = {}
        self.next_id = 1
        self.returns = []
        self.dialect_resources = {}

    def find_base_term(self, term):
        """First PACK/PUNCTURED_PACK in post-order, or None.

        Also returns whether a ZERO_MASK was seen during the walk so callers
        can distinguish "missing input" from "intentional zero-padding ct".
        """
        saw_zero_mask = False
        for t in term.post_order():
            if t.op == HEOp.PACK or t.op == HEOp.PUNCTURED_PACK:
                return t, saw_zero_mask
            if t.op == HEOp.ZERO_MASK:
                saw_zero_mask = True
        return None, saw_zero_mask

    def get_base_term(self, term):
        base, _ = self.find_base_term(term)
        if base is None:
            raise ValueError(f"No base term found for {term}")
        return base

    def get_base_term_name(self, base_term):
        return base_term.cs[0].term.cs[0]

    def get_base_term_secret(self, base_term):
        return base_term.cs[0].term.cs[2]

    def write_vector(self, fn, data):
        # Convert to numpy array for easier handling
        if not isinstance(data, np.ndarray):
            data = np.array(data)

        # Write using numpy savez_compressed
        np.savez_compressed(fn, data=data)

    def read_vector(self, fn):
        """Read a vector from a numpy compressed file."""
        data = np.load(fn)
        return data["data"]

    def to_dense_resource_blob(self, data) -> str:
        # 4-byte little-endian alignment header (0x40 = 64) followed by raw f32 bytes.
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        payload = arr.astype("<f4").tobytes()
        return "0x" + b"\x40\x00\x00\x00".hex() + payload.hex()

    def alloc_resource(self, blob: str) -> str:
        key = f"resource_{len(self.dialect_resources) + 1}"
        self.dialect_resources[key] = blob
        return key

    def eval_mask(self, term):
        if term in self.term_to_id:
            return
        self.term_to_id[term] = f"%{self.next_id}"
        self.term_to_type[term] = self.term_type()
        self.next_id += 1

        out_id = self.term_to_id[term]
        out_type = self.term_to_type[term]
        key = self.alloc_resource(self.to_dense_resource_blob(term.cs[0]))
        line = f"{out_id} = arith.constant dense_resource<{key}> : {out_type}"
        self.lines.append(line)

    def eval_pack(self, term):
        """Pack a plaintext tensor; cache by layout.

        PUNCTURED_PACK applies a per-ct zero mask (``layout.term.cs[4]``)
        in addition to the dense pack — used by conv2d to fuse the
        filter's stride-zero gaps into the pack and save one multiplication
        depth per conv vs. an explicit MASK + MUL.
        """
        layout = term.cs[0]
        if layout not in self.input_cache:
            tensor = layout.term.eval(self.inputs)
            pack_fn = apply_punctured_layout if term.op == HEOp.PUNCTURED_PACK else apply_layout
            self.input_cache[layout] = pack_fn(tensor, layout)
        packing_idx = int(term.metadata.split()[0])
        return self.input_cache[layout][packing_idx]

    def eval_const(self, term):
        out_id = self.term_to_id[term]
        out_type = self.term_to_type[term]
        layout = term.cs[0]
        vector = np.array([term.cs[1]] * self.n)
        packed_tensor = apply_layout(vector, layout)
        arr = np.stack(packed_tensor, axis=0)
        key = self.alloc_resource(self.to_dense_resource_blob(arr))
        line = f"{out_id} = arith.constant dense_resource<{key}> : {out_type}"
        self.lines.append(line)

    def eval_cs(self, term):
        if term in self.term_to_id and term.op not in (HEOp.PACK, HEOp.PUNCTURED_PACK):
            return

        # ZERO_MASK terms have no PACK descendant — they represent all-zero
        # padding ciphertexts. Emit a zero constant instead of extracting
        # from a named input.
        base, saw_zero_mask = self.find_base_term(term)
        if base is None:
            if not saw_zero_mask:
                raise ValueError(f"No PACK found for non-ZERO_MASK term: {term}")
            self.term_to_id[term] = f"%{self.next_id}"
            self.term_to_type[term] = self.term_type()
            self.next_id += 1
            zero_id = self.term_to_id[term]
            zero_type = self.term_to_type[term]
            self.constants.append(f"{zero_id} = arith.constant dense<0.0> : {zero_type}")
            return

        base_term = self.get_base_term_name(base)
        extract_idx = int(base.metadata.split()[0])
        base_term_secret = self.get_base_term_secret(base)

        vector = self.env[term] if term.secret else self.pt_env[term]

        if base_term not in self.term_to_vector:
            self.term_to_vector[base_term] = [
                np.zeros(self.n) for _ in range(len(self.input_cache[base.cs[0]]))
            ]
            self.term_to_id[base_term] = f"%{self.next_id}"
            self.next_id += 1
        self.term_to_vector[base_term][extract_idx] = vector
        base_term_id = self.term_to_id[base_term]
        self.term_to_type[base_term] = self.term_input_type(
            self.input_cache[base.cs[0]], base_term_secret
        )
        self.term_to_secret[base_term] = base_term_secret
        base_term_type = self.term_input_type(self.input_cache[base.cs[0]], False)
        self.term_to_id[term] = f"%{self.next_id}"
        self.term_to_type[term] = self.term_type()
        self.next_id += 1
        extract_term_id = self.term_to_id[term]
        extract_term_type = self.term_to_type[term]
        line = f"{extract_term_id} = tensor.extract_slice {base_term_id} [{extract_idx}, 0] [1, {self.n}] [1, 1] : {base_term_type} to {extract_term_type}"
        self.lines.append(line)

    def eval_rot(self, term):
        """positive == left rotate"""

        self.eval_cs(term.cs[0])
        rot_amt = term.cs[1]
        if rot_amt not in self.term_to_id:
            self.term_to_id[rot_amt] = f"%c{self.next_id}"
            self.term_to_type[rot_amt] = "index"
            self.next_id += 1
            line = f"{self.term_to_id[rot_amt]} = arith.constant {rot_amt} : {self.term_to_type[rot_amt]}"
            self.constants.append(line)

        a_term_id = self.term_to_id[term.cs[0]]
        a_term_type = self.term_to_type[term.cs[0]]
        b_term_id = self.term_to_id[term.cs[1]]
        b_term_type = self.term_to_type[term.cs[1]]
        out_term_id = self.term_to_id[term]
        assert term.cs[0].secret
        line = f"{out_term_id} = tensor_ext.rotate {a_term_id}, {b_term_id} : {a_term_type}, {b_term_type}"
        self.lines.append(line)

    def eval_add(self, term):
        self.eval_cs(term.cs[0])
        self.eval_cs(term.cs[1])
        a_term_id = self.term_to_id[term.cs[0]]
        b_term_id = self.term_to_id[term.cs[1]]
        out_term_id = self.term_to_id[term]
        out_term_type = self.term_to_type[term]
        line = f"{out_term_id} = arith.addf {a_term_id}, {b_term_id} : {out_term_type}"
        self.lines.append(line)

    def eval_sub(self, term):
        self.eval_cs(term.cs[0])
        self.eval_cs(term.cs[1])
        a_term_id = self.term_to_id[term.cs[0]]
        b_term_id = self.term_to_id[term.cs[1]]
        out_term_id = self.term_to_id[term]
        out_term_type = self.term_to_type[term]
        line = f"{out_term_id} = arith.subf {a_term_id}, {b_term_id} : {out_term_type}"
        self.lines.append(line)

    def eval_mul(self, term):
        self.eval_cs(term.cs[0])
        self.eval_cs(term.cs[1])
        a_term_id = self.term_to_id[term.cs[0]]
        b_term_id = self.term_to_id[term.cs[1]]
        out_term_id = self.term_to_id[term]
        out_term_type = self.term_to_type[term]
        line = f"{out_term_id} = arith.mulf {a_term_id}, {b_term_id} : {out_term_type}"
        self.lines.append(line)

    def eval_poly_call(self, term):
        # get the poly call term id and type
        poly_call_term_id = self.term_to_id[term]
        poly_call_term_type = self.term_to_type[term]

        # get the mapped term id and type
        mapped_term_id = self.term_to_id[term.cs[0]]
        assert poly_call_term_type == self.term_to_type[term.cs[0]]

        metadata = term.cs[1]
        func_name = metadata["poly_func"]
        domain_lower = float(metadata["lower_bound"])
        domain_upper = float(metadata["upper_bound"])
        # create the poly call line
        line = f"{poly_call_term_id} = call @{func_name}({mapped_term_id}) {{domain_lower = {domain_lower}, domain_upper = {domain_upper}}} : ({poly_call_term_type}) -> ({poly_call_term_type})"
        self.lines.append(line)
        self.poly_calls.add(func_name)

    def term_input_type(self, vectors, secret):
        if secret:
            return f"tensor<{len(vectors)}x{self.n}xf32> " + "{secret.secret}"
        else:
            return f"tensor<{len(vectors)}x{self.n}xf32>"

    def term_type(self):
        return f"tensor<1x{self.n}xf32>"

    def eval(self, term):
        if term in self.term_to_id:
            return

        if term.op != HEOp.CS:
            self.term_to_id[term] = f"%{self.next_id}"
            self.term_to_type[term] = self.term_type()
            self.next_id += 1

        match term.op:
            case HEOp.PACK:
                self.eval_pack(term)
            case HEOp.CONST:
                self.eval_const(term)
            case HEOp.MASK:
                self.eval_mask(term)
            case HEOp.ADD:
                self.eval_add(term)
            case HEOp.SUB:
                self.eval_sub(term)
            case HEOp.MUL:
                self.eval_mul(term)
            case HEOp.ROT:
                self.eval_rot(term)
            case HEOp.POLY_CALL:
                self.eval_poly_call(term)
            case HEOp.CS:
                self.term_to_id[term] = self.term_to_id[term.cs[0]]
                self.term_to_type[term] = self.term_to_type[term.cs[0]]
            case _:
                raise NotImplementedError(term.op)

    def write_to_file(self):
        print("writing to file...")
        # create header
        parameters = []
        for term, vectors in self.term_to_vector.items():
            term_id = self.term_to_id[term]
            term_type = self.term_to_type[term]
            parameters.append(f"{term_id} : {term_type}")

            if self.term_to_secret.get(term, False):
                continue

            var_name = term_id.lstrip("%")
            fn = f"{self.heir_dir}/inputs/{var_name}.npz"
            vectors_array = np.array(vectors)
            self.write_vector(fn, vectors_array)

        parameter_str = ", ".join(parameters)

        return_types = [self.term_to_type[term] for term in self.returns]
        if len(return_types) > 1:
            return_types_str = "(" + ", ".join(return_types) + ")"
        elif len(return_types) == 1:
            return_types_str = return_types[0]
        else:
            return_types_str = "()"

        lines = []
        lines.append("module {\n")

        if self.fn and self.fn != "forward":
            lines.append(f"  // original function name: {self.fn}\n")
        header = (
            f"  func.func @forward({parameter_str}) -> {return_types_str} " + "{\n"
        )
        lines.append(header)
        for c in self.constants:
            lines.append("    " + c + "\n")
        for line in self.lines:
            lines.append("    " + line + "\n")
        if self.returns:
            return_ids = ", ".join(self.term_to_id[r] for r in self.returns)
            return_type_list = ", ".join(self.term_to_type[r] for r in self.returns)
            lines.append(f"    return {return_ids} : {return_type_list}\n")
        lines.append("  }\n")

        # Per-op private callees mirror HEIR's MNIST reference
        # (tests/Examples/common/mnist/mnist.mlir): only the public @forward
        # carries {secret.secret}; private @relu/@silu/... take plaintext-typed
        # args and HEIR's secret-distribute pass propagates secrecy through the
        # call sites.
        for poly_call in self.poly_calls:
            match poly_call:
                case "relu":
                    relu_lines = [
                        f"\n  func.func private @relu(%arg0: tensor<1x{self.n}xf32>) -> tensor<1x{self.n}xf32> {{\n",
                        "    %cst = arith.constant dense<0.000000e+00> : tensor<f32>\n",
                        f"    %0 = tensor.empty() : tensor<1x{self.n}xf32>\n",
                        f"    %broadcasted = linalg.broadcast ins(%cst : tensor<f32>) outs(%0 : tensor<1x{self.n}xf32>) dimensions = [0, 1]\n",
                        f"    %1 = tensor.empty() : tensor<1x{self.n}xf32>\n",
                        f"    %mapped = linalg.map {{ arith.maximumf }} ins(%arg0, %broadcasted : tensor<1x{self.n}xf32>, tensor<1x{self.n}xf32>) outs(%1 : tensor<1x{self.n}xf32>)\n",
                        f"    return %mapped : tensor<1x{self.n}xf32>\n",
                        "  }\n",
                    ]
                    lines.extend(relu_lines)
                case "silu":
                    # SiLU(x) = x * sigmoid(x). Emit the sigmoid sub-expression
                    # in the exact pattern HEIR's --activation-canonicalizations
                    # rewrites to math_ext.sigmoid (1/(1+exp(-x))), then multiply
                    # by x.
                    n = self.n
                    silu_lines = [
                        f"\n  func.func private @silu(%arg0: tensor<1x{n}xf32>) -> tensor<1x{n}xf32> {{\n",
                        f"    %cst_one = arith.constant dense<1.000000e+00> : tensor<1x{n}xf32>\n",
                        f"    %neg_x = arith.negf %arg0 : tensor<1x{n}xf32>\n",
                        f"    %exp_neg_x = math.exp %neg_x : tensor<1x{n}xf32>\n",
                        f"    %denom = arith.addf %exp_neg_x, %cst_one : tensor<1x{n}xf32>\n",
                        f"    %sigmoid = arith.divf %cst_one, %denom : tensor<1x{n}xf32>\n",
                        f"    %result = arith.mulf %arg0, %sigmoid : tensor<1x{n}xf32>\n",
                        f"    return %result : tensor<1x{n}xf32>\n",
                        "  }\n",
                    ]
                    lines.extend(silu_lines)
                case "exp" | "rsqrt":
                    n = self.n
                    op = f"math.{poly_call}"
                    lines.extend([
                        f"\n  func.func private @{poly_call}(%arg0: tensor<1x{n}xf32>) -> tensor<1x{n}xf32> {{\n",
                        f"    %result = {op} %arg0 : tensor<1x{n}xf32>\n",
                        f"    return %result : tensor<1x{n}xf32>\n",
                        "  }\n",
                    ])
                case _:
                    raise NotImplementedError(poly_call)

        lines.append("}\n")

        if self.dialect_resources:
            lines.append("\n{-#\n")
            lines.append("  dialect_resources: {\n")
            lines.append("    builtin: {\n")
            entries = list(self.dialect_resources.items())
            for i, (key, blob) in enumerate(entries):
                sep = "," if i < len(entries) - 1 else ""
                lines.append(f'      {key}: "{blob}"{sep}\n')
            lines.append("    }\n")
            lines.append("  }\n")
            lines.append("#-}\n")

        with open(f"{self.heir_dir}/{self.fn}.mlir", "w") as f:
            f.writelines(lines)

    def dagify_fhe_circuit(self):
        # ``results`` is reset on every outer-loop iteration so only the
        # *last* kernel contributes return roots; earlier kernels feed the
        # final one via CS edges folded in through ``ct_env``.
        ct_env = {}
        results = []
        for _, cts in self.circuit_ir.items():
            results = []
            for term, ct in cts.items():
                if isinstance(ct, list):
                    for term in ct:
                        for ct_term in term.post_order():
                            for i, cs_ct_term in enumerate(ct_term.cs):
                                if isinstance(cs_ct_term, HETerm):
                                    ct_term.cs[i] = ct_env[cs_ct_term]
                            if ct_term.op == HEOp.CS:
                                ct_env[ct_term] = ct_term.cs[0]
                            else:
                                ct_env[ct_term] = ct_term
                else:
                    for ct_term in ct.post_order():
                        for i, cs_ct_term in enumerate(ct_term.cs):
                            if isinstance(cs_ct_term, HETerm):
                                ct_term.cs[i] = ct_env[cs_ct_term]
                        if ct_term.op == HEOp.CS:
                            ct_env[ct_term] = ct_term.cs[0]
                        else:
                            ct_env[ct_term] = ct_term
                results.append(ct_term)
        return results

    def preprocess_packing(self, cts):
        print("preprocessing packing...")
        for ct in cts:
            for ct_term in ct.post_order():
                if ct_term in self.env:
                    continue
                match ct_term.op:
                    case HEOp.PACK:
                        if not ct_term.secret:
                            self.pt_env[ct_term] = self.eval_pack(ct_term)
                        else:
                            self.env[ct_term] = self.eval_pack(ct_term)
                    case HEOp.PUNCTURED_PACK:
                        # Conv2d filter under a punctured layout. Construction
                        # sites in lower/lower_mask_tensor.py thread layout.secret
                        # through, but conv filters are plaintext today; assert
                        # so a future secret-filter path fails loudly here
                        # rather than silently producing wrong output.
                        assert not ct_term.secret, (
                            "PUNCTURED_PACK with secret=True is unsupported"
                        )
                        self.pt_env[ct_term] = self.eval_pack(ct_term)
                    case HEOp.MASK:
                        # MASK is hardcoded to secret=False at every
                        # construction site (see lower/lower_*.py); assert to
                        # keep that invariant explicit. eval_mask emits the
                        # MLIR constant; pt_env[mask] is filled later in
                        # preprocess_pt_compute (mask data is in ct_term.cs[0]).
                        assert not ct_term.secret, (
                            "MASK with secret=True is unsupported"
                        )
                        self.eval_mask(ct_term)

    def preprocess_pt_compute(self, cts):
        print("preprocessing pt compute...")
        for ct in cts:
            for ct_term in ct.post_order():
                if ct_term.secret:
                    continue
                match ct_term.op:
                    case HEOp.PACK:
                        continue
                    case HEOp.PUNCTURED_PACK:
                        continue
                    case HEOp.MASK:
                        self.pt_env[ct_term] = ct_term.cs[0]
                    case HEOp.ADD:
                        if not ct_term.cs[0].secret and not ct_term.cs[1].secret:
                            assert ct_term.cs[0] in self.pt_env
                            assert ct_term.cs[1] in self.pt_env
                            self.pt_env[ct_term] = [
                                a + b
                                for a, b in zip(
                                    self.pt_env[ct_term.cs[0]],
                                    self.pt_env[ct_term.cs[1]],
                                )
                            ]
                    case HEOp.SUB:
                        if not ct_term.cs[0].secret and not ct_term.cs[1].secret:
                            assert ct_term.cs[0] in self.pt_env
                            assert ct_term.cs[1] in self.pt_env
                            self.pt_env[ct_term] = [
                                a - b
                                for a, b in zip(
                                    self.pt_env[ct_term.cs[0]],
                                    self.pt_env[ct_term.cs[1]],
                                )
                            ]
                    case HEOp.MUL:
                        if not ct_term.cs[0].secret and not ct_term.cs[1].secret:
                            assert ct_term.cs[0] in self.pt_env
                            assert ct_term.cs[1] in self.pt_env
                            self.pt_env[ct_term] = [
                                a * b
                                for a, b in zip(
                                    self.pt_env[ct_term.cs[0]],
                                    self.pt_env[ct_term.cs[1]],
                                )
                            ]
                    case HEOp.ROT:
                        if not ct_term.cs[0].secret:
                            assert ct_term.cs[0] in self.pt_env
                            self.pt_env[ct_term] = [
                                self.pt_env[ct_term.cs[0]][(i + ct_term.cs[1]) % self.n]
                                for i in range(len(self.pt_env[ct_term.cs[0]]))
                            ]
                    case HEOp.INDICES:
                        if not ct_term.secret:
                            tensor = self.inputs[ct_term.cs[0].cs[0]]
                            vector = [0] * self.n
                            for filter_index, position, _ in ct_term.cs[1]:
                                vector[position[0]] = tensor[
                                    filter_index[0], filter_index[1], filter_index[2]
                                ]
                            self.pt_env[ct_term] = vector
                    case HEOp.ZERO_MASK:
                        self.pt_env[ct_term] = [0] * self.n
                    case _:
                        raise NotImplementedError(ct_term.op)

    def run(self):
        cts = self.dagify_fhe_circuit()

        self.preprocess_packing(cts)
        self.preprocess_pt_compute(cts)

        self.returns = []
        for ct in cts:
            for ct_term in ct.post_order():
                if not ct_term.secret or ct_term in self.term_to_id:
                    continue
                self.eval(ct_term)
            self.returns.append(ct)

        self._coalesce_output_cts()
        self.write_to_file()
        print("done!")

    def _coalesce_output_cts(self) -> None:
        """Collapse + insert_slice the per-ct ``tensor<1xN>`` roots into one
        ``tensor<KxN>`` return value. Sidesteps a HEIR
        ``--mlir-to-openfhe-pke`` codegen bug that aliases all rank-2
        unit-batch return wrappers to one ``std::vector<CiphertextT>``
        slot — see ``research-plan/pending-issue.md`` (HEIR-1).
        """
        if len(self.returns) <= 1:
            return
        expected = self.term_type()
        for t in self.returns:
            if self.term_to_type[t] != expected:
                raise ValueError(
                    f"Cannot coalesce heterogeneous return types: "
                    f"{[self.term_to_type[r] for r in self.returns]}"
                )

        k = len(self.returns)
        inner = expected
        coll_type = f"tensor<{self.n}xf32>"
        out_type = f"tensor<{k}x{self.n}xf32>"

        coll_ids = []
        for i, term in enumerate(self.returns):
            cid = f"%out_coll_{i}"
            src = self.term_to_id[term]
            self.lines.append(
                f"{cid} = tensor.collapse_shape {src} [[0, 1]] : "
                f"{inner} into {coll_type}"
            )
            coll_ids.append(cid)

        init_id = "%out_init"
        self.lines.append(f"{init_id} = tensor.empty() : {out_type}")
        prev = init_id
        for i, cid in enumerate(coll_ids):
            cur = f"%out_{i}"
            self.lines.append(
                f"{cur} = tensor.insert_slice {cid} into {prev} "
                f"[{i}, 0] [1, {self.n}] [1, 1] : "
                f"{coll_type} into {out_type}"
            )
            prev = cur

        combined = _CoalescedReturnTerm()
        self.term_to_id[combined] = prev
        self.term_to_type[combined] = out_type
        self.returns = [combined]

    def serialize_results(self, results):
        os.makedirs(f"{self.heir_dir}/results", exist_ok=True)
        self.write_vector(f"{self.heir_dir}/results/result.npz", np.array(results))
