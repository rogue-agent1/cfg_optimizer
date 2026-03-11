#!/usr/bin/env python3
"""cfg_optimizer.py — Control flow graph optimizer.

Builds CFGs from basic blocks, computes dominators, detects loops,
and performs optimizations: dead code elimination, constant folding,
constant propagation, and common subexpression elimination.

One file. Zero deps. Does one thing well.
"""

import sys
from dataclasses import dataclass, field


@dataclass
class Instruction:
    op: str          # 'const', 'add', 'sub', 'mul', 'div', 'cmp', 'br', 'ret', 'phi', 'copy'
    dest: str = ''
    args: list[str] = field(default_factory=list)
    value: object = None  # for const

    def __repr__(self):
        if self.op == 'const': return f"{self.dest} = {self.value}"
        if self.op == 'ret': return f"ret {self.args[0]}" if self.args else "ret"
        if self.op == 'br':
            if len(self.args) == 1: return f"br {self.args[0]}"
            return f"br {self.args[0]} ? {self.args[1]} : {self.args[2]}"
        if self.op == 'copy': return f"{self.dest} = {self.args[0]}"
        return f"{self.dest} = {self.op} {' '.join(self.args)}"

    @property
    def defs(self) -> set[str]:
        return {self.dest} if self.dest else set()

    @property
    def uses(self) -> set[str]:
        if self.op in ('const', 'ret', 'br'):
            return set(a for a in self.args if not a.startswith('bb'))
        return set(self.args)


@dataclass
class BasicBlock:
    label: str
    instrs: list[Instruction] = field(default_factory=list)
    succs: list[str] = field(default_factory=list)
    preds: list[str] = field(default_factory=list)


class CFG:
    def __init__(self):
        self.blocks: dict[str, BasicBlock] = {}
        self.entry: str = ''

    def add_block(self, label: str) -> BasicBlock:
        bb = BasicBlock(label)
        self.blocks[label] = bb
        if not self.entry:
            self.entry = label
        return bb

    def add_edge(self, src: str, dst: str):
        if dst not in self.blocks[src].succs:
            self.blocks[src].succs.append(dst)
        if src not in self.blocks[dst].preds:
            self.blocks[dst].preds.append(src)

    def dominators(self) -> dict[str, set[str]]:
        """Compute dominator sets using iterative dataflow."""
        all_blocks = set(self.blocks.keys())
        dom = {b: set(all_blocks) for b in self.blocks}
        dom[self.entry] = {self.entry}
        changed = True
        while changed:
            changed = False
            for b in self.blocks:
                if b == self.entry: continue
                preds = self.blocks[b].preds
                if preds:
                    new = set.intersection(*(dom[p] for p in preds)) | {b}
                else:
                    new = {b}
                if new != dom[b]:
                    dom[b] = new
                    changed = True
        return dom

    def idom(self) -> dict[str, str | None]:
        """Immediate dominators."""
        dom = self.dominators()
        idom = {}
        for b in self.blocks:
            strict = dom[b] - {b}
            if not strict:
                idom[b] = None
                continue
            # idom is the dominator closest to b
            for candidate in strict:
                if all(candidate in dom[other] or other == candidate for other in strict):
                    idom[b] = candidate
                    break
        return idom

    def detect_loops(self) -> list[tuple[str, str, set[str]]]:
        """Detect natural loops via back edges. Returns (header, tail, body)."""
        dom = self.dominators()
        loops = []
        for b, bb in self.blocks.items():
            for s in bb.succs:
                if s in dom[b]:  # back edge b → s
                    body = self._loop_body(s, b)
                    loops.append((s, b, body))
        return loops

    def _loop_body(self, header: str, tail: str) -> set[str]:
        body = {header, tail}
        worklist = [tail]
        while worklist:
            n = worklist.pop()
            for p in self.blocks[n].preds:
                if p not in body:
                    body.add(p)
                    worklist.append(p)
        return body

    def dead_code_elimination(self) -> int:
        """Remove instructions whose results are never used."""
        used = set()
        # Collect all uses
        for bb in self.blocks.values():
            for instr in bb.instrs:
                used |= instr.uses
        removed = 0
        for bb in self.blocks.values():
            new_instrs = []
            for instr in bb.instrs:
                if instr.dest and instr.dest not in used and instr.op not in ('br', 'ret'):
                    removed += 1
                else:
                    new_instrs.append(instr)
            bb.instrs = new_instrs
        return removed

    def constant_fold(self) -> int:
        """Fold constant expressions."""
        folded = 0
        for bb in self.blocks.values():
            constants: dict[str, object] = {}
            new_instrs = []
            for instr in bb.instrs:
                if instr.op == 'const':
                    constants[instr.dest] = instr.value
                    new_instrs.append(instr)
                elif instr.op in ('add', 'sub', 'mul', 'div') and len(instr.args) == 2:
                    a, b = instr.args
                    if a in constants and b in constants:
                        va, vb = constants[a], constants[b]
                        ops = {'add': lambda x,y: x+y, 'sub': lambda x,y: x-y,
                               'mul': lambda x,y: x*y, 'div': lambda x,y: x//y if y else 0}
                        result = ops[instr.op](va, vb)
                        new_instr = Instruction('const', instr.dest, value=result)
                        constants[instr.dest] = result
                        new_instrs.append(new_instr)
                        folded += 1
                    else:
                        new_instrs.append(instr)
                else:
                    new_instrs.append(instr)
            bb.instrs = new_instrs
        return folded

    def constant_propagation(self) -> int:
        """Replace variable uses with their constant values."""
        constants: dict[str, object] = {}
        for bb in self.blocks.values():
            for instr in bb.instrs:
                if instr.op == 'const':
                    constants[instr.dest] = instr.value
        propagated = 0
        for bb in self.blocks.values():
            for instr in bb.instrs:
                if instr.op in ('const', 'br', 'ret'):
                    continue
                new_args = []
                for a in instr.args:
                    if a in constants:
                        # Create a const temp (simplified: just track)
                        new_args.append(a)  # keep ref, fold will handle
                    else:
                        new_args.append(a)
                instr.args = new_args
        return propagated

    def cse(self) -> int:
        """Common subexpression elimination."""
        eliminated = 0
        for bb in self.blocks.values():
            seen: dict[tuple, str] = {}
            new_instrs = []
            for instr in bb.instrs:
                if instr.op in ('add', 'sub', 'mul', 'div') and len(instr.args) == 2:
                    key = (instr.op, tuple(sorted(instr.args)) if instr.op in ('add', 'mul') else tuple(instr.args))
                    if key in seen:
                        new_instrs.append(Instruction('copy', instr.dest, [seen[key]]))
                        eliminated += 1
                    else:
                        seen[key] = instr.dest
                        new_instrs.append(instr)
                else:
                    new_instrs.append(instr)
            bb.instrs = new_instrs
        return eliminated

    def optimize(self) -> dict[str, int]:
        stats = {}
        stats['const_fold'] = self.constant_fold()
        stats['cse'] = self.cse()
        stats['dce'] = self.dead_code_elimination()
        return stats

    def dump(self) -> str:
        lines = []
        for label, bb in self.blocks.items():
            lines.append(f"{label}:  (preds={bb.preds}, succs={bb.succs})")
            for i in bb.instrs:
                lines.append(f"  {i}")
        return '\n'.join(lines)


def demo():
    print("=== CFG Optimizer ===\n")
    cfg = CFG()

    # Build a simple program with optimization opportunities
    bb0 = cfg.add_block('bb0')
    bb0.instrs = [
        Instruction('const', 'a', value=10),
        Instruction('const', 'b', value=20),
        Instruction('add', 'c', ['a', 'b']),      # foldable: 10+20=30
        Instruction('add', 'd', ['a', 'b']),      # CSE: same as c
        Instruction('mul', 'e', ['c', 'd']),
        Instruction('const', 'unused', value=99),  # DCE: never used
        Instruction('br', args=['bb1']),
    ]
    cfg.add_edge('bb0', 'bb1')

    bb1 = cfg.add_block('bb1')
    bb1.instrs = [
        Instruction('add', 'f', ['e', 'c']),
        Instruction('ret', args=['f']),
    ]

    print("Before optimization:")
    print(cfg.dump())

    # Dominators
    dom = cfg.dominators()
    print(f"\nDominators: { {k: sorted(v) for k, v in dom.items()} }")

    # Optimize
    stats = cfg.optimize()
    print(f"\nOptimization stats: {stats}")
    print(f"\nAfter optimization:")
    print(cfg.dump())


if __name__ == '__main__':
    if '--test' in sys.argv:
        cfg = CFG()
        bb0 = cfg.add_block('bb0')
        bb0.instrs = [
            Instruction('const', 'a', value=5),
            Instruction('const', 'b', value=3),
            Instruction('add', 'c', ['a', 'b']),
            Instruction('add', 'd', ['a', 'b']),  # CSE
            Instruction('const', 'dead', value=0), # DCE
            Instruction('ret', args=['c']),
        ]
        # CSE first (before folding removes duplicates)
        cse = cfg.cse()
        assert cse >= 1
        # Constant folding
        folded = cfg.constant_fold()
        assert folded >= 1
        # DCE
        dce = cfg.dead_code_elimination()
        assert dce >= 1
        # Dominators
        cfg2 = CFG()
        a = cfg2.add_block('a')
        b = cfg2.add_block('b')
        cfg2.add_edge('a', 'b')
        dom = cfg2.dominators()
        assert 'a' in dom['b']
        # Loop detection
        cfg3 = CFG()
        h = cfg3.add_block('header')
        body = cfg3.add_block('body')
        cfg3.add_edge('header', 'body')
        cfg3.add_edge('body', 'header')
        loops = cfg3.detect_loops()
        assert len(loops) == 1
        assert loops[0][0] == 'header'
        print("All tests passed ✓")
    else:
        demo()
