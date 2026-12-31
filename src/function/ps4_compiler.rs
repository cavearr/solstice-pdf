// Copyright (c) 2026 Carlos Venegas Arrabé <carlos@magnitude.es> (https://x.com/cavearr)
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::function::PsOp;
use crate::render::state::Matrix;

/// General PostScript Type 4 Optimizing Compiler:
///   Stack Bytecode (`&[PsOp]`)
///     -> Abstract Stack Simulation (eliminates ALL dup/exch/index/roll/copy/pop!)
///     -> Canonical Register/Expr IR + Algebraic Simplification & Constant Folding
///     -> General Loop Reroller:
///          (A) Exact / Repeated Conditional-Block Reroller (`oraculo`, `firmamento`, etc.)
///          (B) Parameterized Skeleton-Table Loop Reroller (`enigma` & any keyed round function!)
///     -> Metal Shading Language (MSL) GPU Kernel Codegen (with fast multithreaded CPU fallback!)

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Const(f64),
    Reg(u16),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Abs,
    Neg,
    Sqrt,
    Sin,
    Cos,
    Ln,
    Log,
    Floor,
    Ceil,
    Round,
    Trunc,
    Not,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Idiv,
    Mod,
    Exp,
    Atan,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Xor,
    Bitshift,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Simultaneous assignment of expressions to registers `[(reg, expr), ...]`.
    Assign(Vec<(u16, Expr)>),
    /// Conditional block: `if cond { then_body } else { else_body }`.
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    /// Exact rerolled loop: repeat `body` `count` times!
    Repeat {
        count: u32,
        body: Vec<Stmt>,
    },
    /// Parameterized skeleton-table loop: executes `table.len()` iterations where each row selects
    /// a skeleton index and supplies constant parameters `p0, p1`!
    TableLoop {
        /// Unique assignment skeletons; constants at param slots are `Expr::Reg(PARAM_BASE + k)`.
        skeletons: Vec<Vec<(u16, Expr)>>,
        /// Per-iteration `(skeleton_idx, p0, p1)` packed as `[u32; 4]` (or f32).
        rows: Vec<[i32; 4]>,
        /// True if all arithmetic inside skeletons is proven integer-safe (`i32`/`u32`).
        integer_mode: bool,
    },
}

const PARAM_BASE: u16 = 0x8000;
/// ISO 32000-1 §7.10.5 safe stack cap during abstract lowering (prevents `O(2^N)` `copy` blowup
/// and register collision with `PARAM_BASE`).
const MAX_PS4_STACK: usize = 1024;

/// Compiled IR representation of a PostScript Type 4 function.
pub struct CompiledPs4 {
    pub num_inputs: usize,
    pub num_outputs: usize,
    pub num_regs: usize,
    pub domain: Vec<(f64, f64)>,
    pub range: Vec<(f64, f64)>,
    pub stmts: Vec<Stmt>,
    pub out_regs: Vec<u16>,
}

/// Compile a PostScript Type 4 op sequence into canonical, rerolled IR.
/// Returns `None` if the function uses dynamic stack counts or unsupported dynamic control flow
/// (in which case the caller cleanly falls back to the general stack VM!).
pub fn compile_ps4(
    ops: &[PsOp],
    domain: &[(f64, f64)],
    range: &[(f64, f64)],
) -> Option<CompiledPs4> {
    let n_in = domain.len();
    let n_out = range.len();
    if n_in == 0 || n_out == 0 || ops.is_empty() {
        return None;
    }

    // Abstract stack holds `Expr` values. Initially `[Reg(0), Reg(1), ..., Reg(n_in - 1)]`.
    let mut stack: Vec<Expr> = (0..n_in).map(|i| Expr::Reg(i as u16)).collect();
    let mut bool_stack: Vec<bool> = vec![false; n_in];
    let mut max_regs = n_in;
    let mut stmts = Vec::new();

    lower_range(
        ops,
        0,
        ops.len(),
        &mut stack,
        &mut bool_stack,
        &mut max_regs,
        &mut stmts,
        0,
    )?;

    // Flush final stack top `n_out` expressions into output registers
    if stack.len() < n_out {
        return None;
    }
    let base = stack.len() - n_out;
    let mut final_assigns = Vec::with_capacity(n_out);
    let mut out_regs = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let r = (base + i) as u16;
        max_regs = max_regs.max(r as usize + 1);
        final_assigns.push((r, stack[base + i].clone()));
        out_regs.push(r);
    }
    if !final_assigns.is_empty() {
        stmts.push(Stmt::Assign(final_assigns));
    }

    // Run general loop reroller (exact loops + parameterized skeleton-table loops!)
    let stmts = reroll_loops(stmts, domain);
    // If the program did not compress into loops/tables and still has thousands of distinct
    // straight-line statements, bail out cleanly so the caller uses its bounded fallback.
    if stmts.len() > 2048 {
        return None;
    }

    Some(CompiledPs4 {
        num_inputs: n_in,
        num_outputs: n_out,
        num_regs: max_regs,
        domain: domain.to_vec(),
        range: range.to_vec(),
        stmts,
        out_regs,
    })
}

/// Check whether an AST expression has at least `limit` nodes (O(`limit`) bounded traversal).
/// Prevents exponential AST blowup on `dup mul` chains without disturbing small `Repeat`/`TableLoop` bodies!
fn expr_exceeds_nodes(e: &Expr, limit: usize) -> bool {
    fn count(e: &Expr, rem: &mut usize) -> bool {
        if *rem == 0 {
            return true;
        }
        *rem -= 1;
        match e {
            Expr::Const(_) | Expr::Reg(_) => false,
            Expr::Unary(_, a) => count(a, rem),
            Expr::Binary(_, a, b) => count(a, rem) || count(b, rem),
        }
    }
    let mut rem = limit;
    count(e, &mut rem)
}

/// Flush all non-trivial expressions currently on the abstract stack into canonical stack-slot registers
/// `Reg(0)..Reg(stack.len()-1)` so that subsequent expressions stay small and DAG-shared!
fn flush_stack(stack: &mut [Expr], max_regs: &mut usize, stmts: &mut Vec<Stmt>) {
    let mut assigns = Vec::new();
    for (i, expr) in stack.iter_mut().enumerate() {
        let r = i as u16;
        if *expr != Expr::Reg(r) {
            assigns.push((r, std::mem::replace(expr, Expr::Reg(r))));
        }
    }
    *max_regs = (*max_regs).max(stack.len());
    if !assigns.is_empty() {
        stmts.push(Stmt::Assign(assigns));
    }
}

fn lower_range(
    ops: &[PsOp],
    start: usize,
    end: usize,
    stack: &mut Vec<Expr>,
    bool_stack: &mut Vec<bool>,
    max_regs: &mut usize,
    stmts: &mut Vec<Stmt>,
    depth: usize,
) -> Option<()> {
    if depth > 32 {
        return None;
    }
    let mut pc = start;
    while pc < end {
        match &ops[pc] {
            PsOp::Push(v) => {
                if stack.len() >= MAX_PS4_STACK {
                    return None;
                }
                stack.push(Expr::Const(*v));
                bool_stack.push(false);
            }
            PsOp::PushBool(b) => {
                if stack.len() >= MAX_PS4_STACK {
                    return None;
                }
                stack.push(Expr::Const(if *b { 1.0 } else { 0.0 }));
                bool_stack.push(true);
            }
            PsOp::Pop => {
                stack.pop()?;
                bool_stack.pop()?;
            }
            PsOp::Dup => {
                if stack.len() >= MAX_PS4_STACK {
                    return None;
                }
                if expr_exceeds_nodes(stack.last()?, 16) {
                    if stack.len() > 64 || stmts.len() > 250_000 {
                        return None;
                    }
                    flush_stack(stack, max_regs, stmts);
                }
                let top = stack.last()?.clone();
                let tb = *bool_stack.last()?;
                stack.push(top);
                bool_stack.push(tb);
            }
            PsOp::Exch => {
                let n = stack.len();
                if n < 2 {
                    return None;
                }
                stack.swap(n - 1, n - 2);
                bool_stack.swap(n - 1, n - 2);
            }
            PsOp::Index => {
                let Expr::Const(k) = stack.pop()? else {
                    return None;
                };
                bool_stack.pop()?;
                let ki = k as isize;
                if ki < 0 || (ki as usize) >= stack.len() || stack.len() >= MAX_PS4_STACK {
                    return None;
                }
                let idx = stack.len() - 1 - (ki as usize);
                if expr_exceeds_nodes(&stack[idx], 16) {
                    if stack.len() > 64 || stmts.len() > 250_000 {
                        return None;
                    }
                    flush_stack(stack, max_regs, stmts);
                }
                let idx2 = stack.len() - 1 - (ki as usize);
                let val = stack[idx2].clone();
                let vb = bool_stack[idx2];
                stack.push(val);
                bool_stack.push(vb);
            }
            PsOp::Copy => {
                let Expr::Const(k) = stack.pop()? else {
                    return None;
                };
                bool_stack.pop()?;
                if k < 0.0 || !k.is_finite() {
                    return None;
                }
                let ku = k as usize;
                if ku > stack.len() || stack.len().saturating_add(ku) > MAX_PS4_STACK {
                    return None;
                }
                let base = stack.len() - ku;
                if stack[base..].iter().any(|e| expr_exceeds_nodes(e, 16)) {
                    if stack.len() > 64 || stmts.len() > 250_000 {
                        return None;
                    }
                    flush_stack(stack, max_regs, stmts);
                }
                let base = stack.len() - ku;
                for i in 0..ku {
                    let v = stack[base + i].clone();
                    let vb = bool_stack[base + i];
                    stack.push(v);
                    bool_stack.push(vb);
                }
            }
            PsOp::Roll => {
                let Expr::Const(jf) = stack.pop()? else {
                    return None;
                };
                bool_stack.pop()?;
                let Expr::Const(nf) = stack.pop()? else {
                    return None;
                };
                bool_stack.pop()?;
                let n = nf as i64;
                let j = jf as i64;
                if n < 0 || (n as usize) > stack.len() {
                    return None;
                }
                if n > 1 {
                    let nu = n as usize;
                    let shift = ((j % n) + n) as usize % nu;
                    let base = stack.len() - nu;
                    stack[base..].rotate_right(shift);
                    bool_stack[base..].rotate_right(shift);
                }
            }
            PsOp::JumpIfFalse(target) => {
                let cond = stack.pop()?;
                bool_stack.pop()?;
                let t = *target;
                if t > end || t <= pc {
                    return None;
                }

                // Dead-branch elimination when condition is statically constant (crushes `funcion_enorme`!)
                if let Expr::Const(cv) = cond {
                    // Check if there is an else branch (`Jump(after_else)` at `t - 1`)
                    if t >= pc + 2 {
                        if let PsOp::Jump(after_else) = ops[t - 1] {
                            if after_else <= end && after_else > t {
                                if cv != 0.0 {
                                    lower_range(ops, pc + 1, t - 1, stack, bool_stack, max_regs, stmts, depth + 1)?;
                                } else {
                                    lower_range(ops, t, after_else, stack, bool_stack, max_regs, stmts, depth + 1)?;
                                }
                                pc = after_else;
                                continue;
                            }
                        }
                    }
                    if cv != 0.0 {
                        lower_range(ops, pc + 1, t, stack, bool_stack, max_regs, stmts, depth + 1)?;
                    }
                    pc = t;
                    continue;
                }

                // Flush live stack TOGETHER with `cond` using simultaneous `Stmt::Assign` so flushing
                // cannot clobber any register referenced inside `cond` (e.g. `exch 0.5 gt {1} {0} ifelse`)!
                stack.push(cond);
                flush_stack(stack, max_regs, stmts);
                let cond = stack.pop()?;

                // Detect `ifelse` vs `if` (`A3-BAJO-01`: strict `ae > t` so trailing empty-else inside `if` does not misclassify)
                let else_end = if t >= pc + 2 {
                    if let PsOp::Jump(ae) = ops[t - 1] {
                        if ae <= end && ae > t {
                            Some(ae)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(ae) = else_end {
                    let mut then_stack = stack.clone();
                    let mut then_bool = bool_stack.clone();
                    let mut then_stmts = Vec::new();
                    lower_range(ops, pc + 1, t - 1, &mut then_stack, &mut then_bool, max_regs, &mut then_stmts, depth + 1)?;
                    flush_stack(&mut then_stack, max_regs, &mut then_stmts);

                    let mut else_stack = stack.clone();
                    let mut else_bool = bool_stack.clone();
                    let mut else_stmts = Vec::new();
                    lower_range(ops, t, ae, &mut else_stack, &mut else_bool, max_regs, &mut else_stmts, depth + 1)?;
                    flush_stack(&mut else_stack, max_regs, &mut else_stmts);

                    if then_stack.len() != else_stack.len() {
                        return None;
                    }
                    *stack = then_stack;
                    for i in 0..then_bool.len() {
                        then_bool[i] = then_bool[i] && else_bool[i];
                    }
                    *bool_stack = then_bool;
                    stmts.push(Stmt::If {
                        cond,
                        then_body: then_stmts,
                        else_body: else_stmts,
                    });
                    pc = ae;
                    continue;
                } else {
                    let mut then_stack = stack.clone();
                    let mut then_bool = bool_stack.clone();
                    let mut then_stmts = Vec::new();
                    lower_range(ops, pc + 1, t, &mut then_stack, &mut then_bool, max_regs, &mut then_stmts, depth + 1)?;
                    flush_stack(&mut then_stack, max_regs, &mut then_stmts);
                    if then_stack.len() != stack.len() {
                        return None;
                    }
                    for i in 0..bool_stack.len() {
                        bool_stack[i] = bool_stack[i] && then_bool[i];
                    }
                    stmts.push(Stmt::If {
                        cond,
                        then_body: then_stmts,
                        else_body: Vec::new(),
                    });
                    pc = t;
                    continue;
                }
            }
            PsOp::Jump(t) => {
                if *t > end || *t <= pc {
                    return None;
                }
                pc = *t;
                continue;
            }
            PsOp::Cvr => {
                if let Some(b) = bool_stack.last_mut() {
                    *b = false;
                }
            }
            PsOp::Abs => { apply_un(stack, UnOp::Abs)?; *bool_stack.last_mut()? = false; }
            PsOp::Neg => { apply_un(stack, UnOp::Neg)?; *bool_stack.last_mut()? = false; }
            PsOp::Sqrt => { apply_un(stack, UnOp::Sqrt)?; *bool_stack.last_mut()? = false; }
            PsOp::Sin => { apply_un(stack, UnOp::Sin)?; *bool_stack.last_mut()? = false; }
            PsOp::Cos => { apply_un(stack, UnOp::Cos)?; *bool_stack.last_mut()? = false; }
            PsOp::Ln => { apply_un(stack, UnOp::Ln)?; *bool_stack.last_mut()? = false; }
            PsOp::Log => { apply_un(stack, UnOp::Log)?; *bool_stack.last_mut()? = false; }
            PsOp::Floor => { apply_un(stack, UnOp::Floor)?; *bool_stack.last_mut()? = false; }
            PsOp::Ceiling => { apply_un(stack, UnOp::Ceil)?; *bool_stack.last_mut()? = false; }
            PsOp::Round => { apply_un(stack, UnOp::Round)?; *bool_stack.last_mut()? = false; }
            PsOp::Truncate | PsOp::Cvi => { apply_un(stack, UnOp::Trunc)?; *bool_stack.last_mut()? = false; }
            PsOp::Not => {
                // `A3-ALTO-10` (ISO 32000-1 Table 42): boolean `not` vs integer bitwise `not` (`!n`).
                let is_b = *bool_stack.last()?;
                if is_b {
                    apply_un(stack, UnOp::Not)?;
                } else {
                    apply_un(stack, UnOp::BitNot)?;
                }
            }
            PsOp::Add => { apply_bin(stack, BinOp::Add)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Sub => { apply_bin(stack, BinOp::Sub)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Mul => { apply_bin(stack, BinOp::Mul)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Div => { apply_bin(stack, BinOp::Div)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Idiv => { apply_bin(stack, BinOp::Idiv)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Mod => {
                apply_bin(stack, BinOp::Mod)?;
                bool_stack.pop()?;
                *bool_stack.last_mut()? = false;
                // Checkpoint after modular / bitmask range-reduction ops in straight-line code
                // so iterative rounds lower to clean, self-contained `Stmt::Assign` blocks for the reroller.
                if depth == 0 && stack.len() <= 8 {
                    flush_stack(stack, max_regs, stmts);
                }
            }
            PsOp::Exp => { apply_bin(stack, BinOp::Exp)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Atan => { apply_bin(stack, BinOp::Atan)?; bool_stack.pop()?; *bool_stack.last_mut()? = false; }
            PsOp::Eq => { apply_bin(stack, BinOp::Eq)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::Ne => { apply_bin(stack, BinOp::Ne)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::Lt => { apply_bin(stack, BinOp::Lt)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::Le => { apply_bin(stack, BinOp::Le)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::Gt => { apply_bin(stack, BinOp::Gt)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::Ge => { apply_bin(stack, BinOp::Ge)?; bool_stack.pop()?; *bool_stack.last_mut()? = true; }
            PsOp::And => {
                apply_bin(stack, BinOp::And)?;
                let b2 = bool_stack.pop()?;
                let b1 = bool_stack.last_mut()?;
                *b1 = *b1 && b2;
                if depth == 0 && stack.len() <= 8 {
                    flush_stack(stack, max_regs, stmts);
                }
            }
            PsOp::Or => {
                apply_bin(stack, BinOp::Or)?;
                let b2 = bool_stack.pop()?;
                let b1 = bool_stack.last_mut()?;
                *b1 = *b1 && b2;
            }
            PsOp::Xor => {
                apply_bin(stack, BinOp::Xor)?;
                let b2 = bool_stack.pop()?;
                let b1 = bool_stack.last_mut()?;
                *b1 = *b1 && b2;
            }
            PsOp::Bitshift => {
                apply_bin(stack, BinOp::Bitshift)?;
                bool_stack.pop()?;
                *bool_stack.last_mut()? = false;
            }
        }

        // Prevent expression tree blowup in giant straight-line basic blocks
        if stack.last().map(expr_depth).unwrap_or(0) > 10 {
            flush_stack(stack, max_regs, stmts);
        }

        pc += 1;
    }
    Some(())
}

fn expr_depth(e: &Expr) -> usize {
    match e {
        Expr::Const(_) | Expr::Reg(_) => 1,
        Expr::Unary(_, a) => 1 + expr_depth(a),
        Expr::Binary(_, a, b) => 1 + expr_depth(a).max(expr_depth(b)),
    }
}

/// Canonical algebraic key so commutative operands (`a + b` vs `b + a`, `a * b` vs `b * a`)
/// always sort into identical order!
fn expr_rank(e: &Expr) -> (u8, u64) {
    match e {
        Expr::Reg(r) => (0, *r as u64),
        Expr::Const(c) => (1, c.to_bits()),
        Expr::Unary(op, a) => (2, ((*op as u64) << 32) ^ expr_rank(a).1.rotate_left(7)),
        Expr::Binary(op, a, b) => (
            3,
            ((*op as u64) << 40) ^ expr_rank(a).1.rotate_left(11) ^ expr_rank(b).1.rotate_left(3),
        ),
    }
}

/// Algebraic canonicalization & constant folding (automatically undoes ALL `Pluma.postscript` rewrites!).
fn apply_un(stack: &mut Vec<Expr>, op: UnOp) -> Option<()> {
    let a = stack.pop()?;
    let res = match (op, a) {
        (UnOp::Neg, Expr::Const(x)) => Expr::Const(-x),
        (UnOp::Abs, Expr::Const(x)) => Expr::Const(x.abs()),
        (UnOp::Abs, Expr::Unary(UnOp::Neg, inner)) => Expr::Unary(UnOp::Abs, inner),
        // `abs(a - b)` == `abs(b - a)`: canonicalize operand order (undoes `sub neg abs` vs `exch sub abs`!)
        (UnOp::Abs, Expr::Binary(BinOp::Sub, x, y)) => {
            if expr_rank(&y) < expr_rank(&x) {
                Expr::Unary(UnOp::Abs, Box::new(Expr::Binary(BinOp::Sub, y, x)))
            } else {
                Expr::Unary(UnOp::Abs, Box::new(Expr::Binary(BinOp::Sub, x, y)))
            }
        }
        (UnOp::Neg, Expr::Unary(UnOp::Neg, inner)) => *inner,
        // `-(a - b)` -> `b - a` (undoes `exch sub` -> `sub neg`!)
        (UnOp::Neg, Expr::Binary(BinOp::Sub, x, y)) => Expr::Binary(BinOp::Sub, y, x),
        // `not(a < b)` -> `a >= b`, etc. (undoes `lt/ge/gt/le` -> opposite + `not`!)
        (UnOp::Not, Expr::Binary(BinOp::Lt, x, y)) => make_bin(BinOp::Ge, *x, *y),
        (UnOp::Not, Expr::Binary(BinOp::Le, x, y)) => make_bin(BinOp::Gt, *x, *y),
        (UnOp::Not, Expr::Binary(BinOp::Gt, x, y)) => make_bin(BinOp::Le, *x, *y),
        (UnOp::Not, Expr::Binary(BinOp::Ge, x, y)) => make_bin(BinOp::Lt, *x, *y),
        (UnOp::Not, Expr::Binary(BinOp::Eq, x, y)) => make_bin(BinOp::Ne, *x, *y),
        (UnOp::Not, Expr::Binary(BinOp::Ne, x, y)) => make_bin(BinOp::Eq, *x, *y),
        (UnOp::Not, Expr::Unary(UnOp::Not, inner)) => *inner,
        (UnOp::Not, Expr::Const(x)) => Expr::Const(if x == 0.0 { 1.0 } else { 0.0 }),
        (UnOp::BitNot, Expr::Const(x)) => Expr::Const((!(x.trunc() as i64)) as f64),
        (op, x) => Expr::Unary(op, Box::new(x)),
    };
    stack.push(res);
    Some(())
}

fn apply_bin(stack: &mut Vec<Expr>, op: BinOp) -> Option<()> {
    let b = stack.pop()?;
    let a = stack.pop()?;
    stack.push(make_bin(op, a, b));
    Some(())
}

fn make_bin(op: BinOp, a: Expr, b: Expr) -> Expr {
    // Constant folding
    if let (Expr::Const(x), Expr::Const(y)) = (&a, &b) {
        let folded = match op {
            BinOp::Add => Some(x + y),
            BinOp::Sub => Some(x - y),
            BinOp::Mul => Some(x * y),
            BinOp::Div if *y != 0.0 => Some(x / y),
            BinOp::Lt => Some(if x < y { 1.0 } else { 0.0 }),
            BinOp::Le => Some(if x <= y { 1.0 } else { 0.0 }),
            BinOp::Gt => Some(if x > y { 1.0 } else { 0.0 }),
            BinOp::Ge => Some(if x >= y { 1.0 } else { 0.0 }),
            BinOp::Eq => Some(if x == y { 1.0 } else { 0.0 }),
            BinOp::Ne => Some(if x != y { 1.0 } else { 0.0 }),
            _ => None,
        };
        if let Some(v) = folded {
            return Expr::Const(v);
        }
    }

    match op {
        // `x + x` -> `x * 2.0` (undoes `2 mul` -> `dup add`!)
        BinOp::Add if a == b => make_bin(BinOp::Mul, a, Expr::Const(2.0)),
        // `x - (-c)` -> `x + c` (undoes `1 add` -> `-1 sub`!)
        BinOp::Sub => {
            if let Expr::Const(c) = b {
                if c < 0.0 {
                    return make_bin(BinOp::Add, a, Expr::Const(-c));
                }
            }
            Expr::Binary(BinOp::Sub, Box::new(a), Box::new(b))
        }
        // Canonicalize comparisons: always orient `>` to `<` and `>=` to `<=`!
        // (Undoes `4 lt` vs `4 exch gt`!)
        BinOp::Gt => Expr::Binary(BinOp::Lt, Box::new(b), Box::new(a)),
        BinOp::Ge => Expr::Binary(BinOp::Le, Box::new(b), Box::new(a)),
        // Commutative ops: sort operands deterministically
        BinOp::Add | BinOp::Mul | BinOp::Eq | BinOp::Ne | BinOp::And | BinOp::Or | BinOp::Xor => {
            if expr_rank(&b) < expr_rank(&a) {
                Expr::Binary(op, Box::new(b), Box::new(a))
            } else {
                Expr::Binary(op, Box::new(a), Box::new(b))
            }
        }
        other => Expr::Binary(other, Box::new(a), Box::new(b)),
    }
}

// -----------------------------------------------------------------------------
// General Loop Reroller: (A) Exact Repeated Periods & (B) Parameterized Skeleton Tables
// -----------------------------------------------------------------------------

fn reroll_loops(stmts: Vec<Stmt>, domain: &[(f64, f64)]) -> Vec<Stmt> {
    // Pass A: Exact period-k repetition (k = 1..=4, catches `oraculo` period=1 & `firmamento` period=2!)
    let mut out = Vec::new();
    let mut i = 0usize;
    let n = stmts.len();
    while i < n {
        let mut best: Option<(usize, usize)> = None; // (period, reps)
        for p in 1..=4usize {
            if i + p * 2 > n {
                continue;
            }
            let mut reps = 1usize;
            while i + (reps + 1) * p <= n && stmts[i..i + p] == stmts[i + reps * p..i + (reps + 1) * p] {
                reps += 1;
            }
            if reps >= 8 {
                best = Some((p, reps));
                break;
            }
        }
        if let Some((p, reps)) = best {
            out.push(Stmt::Repeat {
                count: reps as u32,
                body: stmts[i..i + p].to_vec(),
            });
            i += p * reps;
        } else {
            out.push(stmts[i].clone());
            i += 1;
        }
    }

    // Pass B: Parameterized Skeleton-Table Reroller for long runs of `Stmt::Assign`
    // (catches `enigma` 100,000 Feistel rounds with arbitrary mixed linear/quadratic shapes & keys!)
    reroll_skeleton_tables(out, domain)
}

/// Extract structural skeleton of an `Assign` statement by replacing integer constants
/// (except loop-invariant modulus) with `Expr::Reg(PARAM_BASE + k)`.
fn extract_skeleton(assigns: &[(u16, Expr)]) -> Option<(Vec<(u16, Expr)>, Vec<i32>)> {
    let mut params = Vec::new();
    let mut skel = Vec::with_capacity(assigns.len());
    for (r, e) in assigns {
        let se = abstract_consts(e, &mut params, false)?;
        skel.push((*r, se));
    }
    if params.len() > 3 {
        return None;
    }
    Some((skel, params))
}

fn abstract_consts(e: &Expr, params: &mut Vec<i32>, keep_const: bool) -> Option<Expr> {
    match e {
        Expr::Reg(r) => Some(Expr::Reg(*r)),
        Expr::Const(c) => {
            if !c.is_finite() || c.fract() != 0.0 || c.abs() > 16_000_000.0 {
                return None;
            }
            if keep_const {
                return Some(Expr::Const(*c));
            }
            let slot = params.len() as u16;
            params.push(*c as i32);
            Some(Expr::Reg(PARAM_BASE + slot))
        }
        Expr::Unary(op, a) => Some(Expr::Unary(*op, Box::new(abstract_consts(a, params, false)?))),
        Expr::Binary(BinOp::Mod, a, b) => {
            // Keep literal modulus divisor inline so GPU compiles `% P` to fast multiply-high!
            let sa = abstract_consts(a, params, false)?;
            let sb = abstract_consts(b, params, true)?;
            Some(Expr::Binary(BinOp::Mod, Box::new(sa), Box::new(sb)))
        }
        Expr::Binary(BinOp::And, a, b) => {
            // Keep literal bitmasks inline so GPU compiles `& MASK` to a 1-cycle immediate AND!
            let keep_a = matches!(**a, Expr::Const(_));
            let keep_b = matches!(**b, Expr::Const(_));
            let sa = abstract_consts(a, params, keep_a)?;
            let sb = abstract_consts(b, params, keep_b)?;
            Some(Expr::Binary(BinOp::And, Box::new(sa), Box::new(sb)))
        }
        Expr::Binary(op, a, b) => {
            let sa = abstract_consts(a, params, false)?;
            let sb = abstract_consts(b, params, false)?;
            Some(Expr::Binary(*op, Box::new(sa), Box::new(sb)))
        }
    }
}

/// Upper bound for provably overflow-free `u32` arithmetic in `TableLoop`:
/// `32768 * 32768 = 1_073_741_824 < u32::MAX / 4`, leaving 4x headroom for additions/XORs.
const UINT_SAFE_BOUND: f64 = 32_768.0;
const UINT_SAFE_BOUND_I32: i32 = 32_768;

fn is_small_nonneg_const(c: f64) -> bool {
    c.is_finite() && c.fract() == 0.0 && c >= 0.0 && c <= UINT_SAFE_BOUND
}

fn is_pos_small_const(c: f64) -> bool {
    c.is_finite() && c.fract() == 0.0 && c >= 1.0 && c <= UINT_SAFE_BOUND
}

fn expr_produces_int(e: &Expr, int_regs: &std::collections::HashSet<u16>) -> bool {
    match e {
        Expr::Const(c) => c.is_finite() && c.fract() == 0.0 && c.abs() < 16_000_000.0,
        Expr::Reg(r) => *r >= PARAM_BASE || int_regs.contains(r),
        Expr::Unary(UnOp::Trunc | UnOp::Floor | UnOp::Ceil | UnOp::Round, _) => true,
        Expr::Unary(UnOp::Abs | UnOp::Neg, a) => expr_produces_int(a, int_regs),
        Expr::Binary(
            BinOp::Add
            | BinOp::Sub
            | BinOp::Mul
            | BinOp::Mod
            | BinOp::Idiv
            | BinOp::And
            | BinOp::Or
            | BinOp::Xor
            | BinOp::Bitshift,
            a,
            b,
        ) => expr_produces_int(a, int_regs) && expr_produces_int(b, int_regs),
        _ => false,
    }
}

fn expr_produces_nonneg(e: &Expr, nonneg_regs: &std::collections::HashSet<u16>) -> bool {
    match e {
        Expr::Const(c) => c.is_finite() && *c >= 0.0,
        Expr::Reg(r) => *r >= PARAM_BASE || nonneg_regs.contains(r),
        Expr::Unary(UnOp::Abs, _) => true,
        Expr::Unary(UnOp::Trunc | UnOp::Floor | UnOp::Ceil | UnOp::Round | UnOp::Sqrt, a) => {
            expr_produces_nonneg(a, nonneg_regs)
        }
        Expr::Binary(
            BinOp::Add | BinOp::Mul | BinOp::Mod | BinOp::Idiv | BinOp::And | BinOp::Or | BinOp::Xor,
            a,
            b,
        ) => expr_produces_nonneg(a, nonneg_regs) && expr_produces_nonneg(b, nonneg_regs),
        _ => false,
    }
}

fn expr_produces_small_nonneg(
    e: &Expr,
    small_regs: &std::collections::HashSet<u16>,
    nonneg_regs: &std::collections::HashSet<u16>,
) -> bool {
    match e {
        Expr::Const(c) => is_small_nonneg_const(*c),
        Expr::Reg(r) => *r >= PARAM_BASE || small_regs.contains(r),
        Expr::Unary(UnOp::Trunc | UnOp::Floor | UnOp::Ceil | UnOp::Round, a) => {
            expr_produces_small_nonneg(a, small_regs, nonneg_regs)
        }
        Expr::Binary(BinOp::Mod, a, b) => {
            expr_produces_nonneg(a, nonneg_regs)
                && matches!(b.as_ref(), Expr::Const(m) if is_pos_small_const(*m))
        }
        Expr::Binary(BinOp::And, a, b) => {
            (expr_produces_nonneg(a, nonneg_regs)
                && matches!(b.as_ref(), Expr::Const(m) if is_small_nonneg_const(*m)))
                || (expr_produces_nonneg(b, nonneg_regs)
                    && matches!(a.as_ref(), Expr::Const(m) if is_small_nonneg_const(*m)))
        }
        _ => false,
    }
}

/// Exact `u128` interval upper-bound analysis (`A3-ALTO-13`): returns `Some(max_val)` iff `e`
/// is provably non-negative integer and every intermediate expression stays `<= u32::MAX`.
fn uint_expr_max_bound(
    e: &Expr,
    allowed_regs: &std::collections::HashSet<u16>,
    depth: u8,
) -> Option<u128> {
    if depth > 12 {
        return None;
    }
    let val = match e {
        Expr::Reg(r) if *r >= PARAM_BASE || allowed_regs.contains(r) => UINT_SAFE_BOUND as u128,
        Expr::Const(c) if is_small_nonneg_const(*c) => *c as u128,
        Expr::Unary(UnOp::Abs | UnOp::Trunc | UnOp::Floor | UnOp::Ceil, a) => {
            uint_expr_max_bound(a, allowed_regs, depth + 1)?
        }
        Expr::Binary(BinOp::Mul, a, b) => {
            let va = uint_expr_max_bound(a, allowed_regs, depth + 1)?;
            let vb = uint_expr_max_bound(b, allowed_regs, depth + 1)?;
            va.checked_mul(vb)?
        }
        Expr::Binary(BinOp::Add, a, b) => {
            let va = uint_expr_max_bound(a, allowed_regs, depth + 1)?;
            let vb = uint_expr_max_bound(b, allowed_regs, depth + 1)?;
            va.checked_add(vb)?
        }
        Expr::Binary(BinOp::And, a, b) => {
            let va = uint_expr_max_bound(a, allowed_regs, depth + 1)?;
            let vb = uint_expr_max_bound(b, allowed_regs, depth + 1)?;
            va.min(vb)
        }
        Expr::Binary(BinOp::Or | BinOp::Xor, a, b) => {
            let va = uint_expr_max_bound(a, allowed_regs, depth + 1)?;
            let vb = uint_expr_max_bound(b, allowed_regs, depth + 1)?;
            let m = va.max(vb);
            if m == 0 { 0 } else { (1u128 << (128 - m.leading_zeros())) - 1 }
        }
        Expr::Binary(BinOp::Mod, a, b) => {
            let _va = uint_expr_max_bound(a, allowed_regs, depth + 1)?;
            if let Expr::Const(m) = b.as_ref() {
                if is_pos_small_const(*m) {
                    (*m as u128).saturating_sub(1)
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        _ => return None,
    };
    if val <= u32::MAX as u128 {
        Some(val)
    } else {
        None
    }
}

/// Each assignment in an `integer_mode` skeleton must keep its output register in `[0, UINT_SAFE_BOUND]`
/// so the loop invariant holds across arbitrarily many iterations without ever overflowing `u32`.
fn is_uint_safe_assign_rhs(e: &Expr, allowed_regs: &std::collections::HashSet<u16>) -> bool {
    match e {
        Expr::Reg(r) => *r >= PARAM_BASE || allowed_regs.contains(r),
        Expr::Const(c) => is_small_nonneg_const(*c),
        Expr::Binary(BinOp::Mod, a, b) => {
            matches!(b.as_ref(), Expr::Const(m) if is_pos_small_const(*m))
                && uint_expr_max_bound(a, allowed_regs, 0).is_some()
        }
        Expr::Binary(BinOp::And, a, b) => {
            (matches!(b.as_ref(), Expr::Const(m) if is_small_nonneg_const(*m))
                && uint_expr_max_bound(a, allowed_regs, 0).is_some())
                || (matches!(a.as_ref(), Expr::Const(m) if is_small_nonneg_const(*m))
                    && uint_expr_max_bound(b, allowed_regs, 0).is_some())
        }
        _ => false,
    }
}

fn update_assign_facts(
    assigns: &[(u16, Expr)],
    int_regs: &mut std::collections::HashSet<u16>,
    nonneg_regs: &mut std::collections::HashSet<u16>,
    small_regs: &mut std::collections::HashSet<u16>,
) {
    // Evaluate simultaneously using pre-assignment facts
    let updates: Vec<(u16, bool, bool, bool)> = assigns
        .iter()
        .map(|(r, e)| {
            let is_i = expr_produces_int(e, int_regs);
            let is_nn = expr_produces_nonneg(e, nonneg_regs);
            let is_sm = expr_produces_small_nonneg(e, small_regs, nonneg_regs);
            (*r, is_i, is_nn, is_sm)
        })
        .collect();
    for (r, is_i, is_nn, is_sm) in updates {
        if is_i {
            int_regs.insert(r);
        } else {
            int_regs.remove(&r);
        }
        if is_nn {
            nonneg_regs.insert(r);
        } else {
            nonneg_regs.remove(&r);
        }
        if is_sm {
            small_regs.insert(r);
        } else {
            small_regs.remove(&r);
        }
    }
}

fn skeletons_qualify_uint(
    skeletons: &[Vec<(u16, Expr)>],
    rows: &[[i32; 4]],
    int_regs: &std::collections::HashSet<u16>,
    small_regs: &std::collections::HashSet<u16>,
) -> bool {
    if !rows.iter().all(|r| {
        (0..=UINT_SAFE_BOUND_I32).contains(&r[1])
            && (0..=UINT_SAFE_BOUND_I32).contains(&r[2])
            && (0..=UINT_SAFE_BOUND_I32).contains(&r[3])
    }) {
        return false;
    }
    let allowed: std::collections::HashSet<u16> =
        int_regs.intersection(small_regs).copied().collect();
    // Every register read or written inside the loop must stay in `[0, UINT_SAFE_BOUND]` as exact uint.
    let mut written = std::collections::HashSet::new();
    for sk in skeletons {
        for (r, _) in sk {
            written.insert(*r);
        }
    }
    // Any register read on iteration 0 must already be in `allowed`.
    let mut read_regs = Vec::new();
    for sk in skeletons {
        for (_, e) in sk {
            collect_regs(e, &mut read_regs);
        }
    }
    if !read_regs.iter().all(|r| allowed.contains(r)) {
        return false;
    }
    let mut loop_allowed = allowed;
    loop_allowed.extend(written.iter().copied());
    skeletons
        .iter()
        .all(|sk| sk.iter().all(|(_, e)| is_uint_safe_assign_rhs(e, &loop_allowed)))
}

fn reroll_skeleton_tables(stmts: Vec<Stmt>, domain: &[(f64, f64)]) -> Vec<Stmt> {
    let mut int_regs: std::collections::HashSet<u16> = std::collections::HashSet::new();
    let mut nonneg_regs: std::collections::HashSet<u16> = std::collections::HashSet::new();
    let mut small_regs: std::collections::HashSet<u16> = std::collections::HashSet::new();
    for (idx, &(d0, d1)) in domain.iter().enumerate() {
        if d0.is_finite() && d1.is_finite() {
            let lo = d0.min(d1);
            let hi = d0.max(d1);
            if lo >= 0.0 {
                nonneg_regs.insert(idx as u16);
                if hi <= UINT_SAFE_BOUND {
                    small_regs.insert(idx as u16);
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut i = 0usize;
    let n = stmts.len();

    while i < n {
        // Look for a contiguous run of >= 32 `Stmt::Assign` with <= 64 distinct skeletons
        if let Stmt::Assign(ref first_assigns) = stmts[i] {
            let mut skeletons: Vec<Vec<(u16, Expr)>> = Vec::new();
            let mut rows: Vec<[i32; 4]> = Vec::new();
            let mut j = i;
            while j < n {
                let Stmt::Assign(ref assigns) = stmts[j] else {
                    break;
                };
                let Some((skel, params)) = extract_skeleton(assigns) else {
                    break;
                };
                let sid = if let Some(pos) = skeletons.iter().position(|s| s == &skel) {
                    pos
                } else {
                    if skeletons.len() >= 64 {
                        break;
                    }
                    skeletons.push(skel);
                    skeletons.len() - 1
                };
                let p0 = params.first().copied().unwrap_or(0);
                let p1 = params.get(1).copied().unwrap_or(0);
                let p2 = params.get(2).copied().unwrap_or(0);
                rows.push([sid as i32, p0, p1, p2]);
                j += 1;
            }
            if rows.len() >= 32 {
                let integer_mode = skeletons_qualify_uint(&skeletons, &rows, &int_regs, &small_regs);
                if !integer_mode && rows.len() >= 33 {
                    // If `stmts[i]` is a preamble step that establishes exact bounded-integer
                    // registers (e.g., `cvi`/`floor` on domain inputs), peel it off so the
                    // remaining `>= 32` iterations can run in provably-sound `uint` mode!
                    let mut next_int = int_regs.clone();
                    let mut next_nn = nonneg_regs.clone();
                    let mut next_sm = small_regs.clone();
                    update_assign_facts(first_assigns, &mut next_int, &mut next_nn, &mut next_sm);
                    let prev_ready = int_regs.intersection(&small_regs).count();
                    let next_ready = next_int.intersection(&next_sm).count();
                    if next_ready > prev_ready {
                        int_regs = next_int;
                        nonneg_regs = next_nn;
                        small_regs = next_sm;
                        out.push(stmts[i].clone());
                        i += 1;
                        continue;
                    }
                }
                if !integer_mode {
                    // Conservatively clear facts for registers written by a float TableLoop
                    for sk in &skeletons {
                        for (r, _) in sk {
                            int_regs.remove(r);
                            nonneg_regs.remove(r);
                            small_regs.remove(r);
                        }
                    }
                } else {
                    for sk in &skeletons {
                        for (r, _) in sk {
                            int_regs.insert(*r);
                            nonneg_regs.insert(*r);
                            small_regs.insert(*r);
                        }
                    }
                }
                out.push(Stmt::TableLoop {
                    skeletons,
                    rows,
                    integer_mode,
                });
                i = j;
                continue;
            }
        }
        match &stmts[i] {
            Stmt::Assign(assigns) => {
                update_assign_facts(assigns, &mut int_regs, &mut nonneg_regs, &mut small_regs);
            }
            _ => {
                int_regs.clear();
                nonneg_regs.clear();
                small_regs.clear();
            }
        }
        out.push(stmts[i].clone());
        i += 1;
    }
    out
}

// -----------------------------------------------------------------------------
// Metal Shading Language (MSL) Codegen + Execution for Type 1 Shadings
// -----------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalShadeParams {
    inv_a: f32,
    inv_b: f32,
    inv_c: f32,
    inv_d: f32,
    inv_e: f32,
    inv_f: f32,
    inv_a_lo: f32,
    inv_b_lo: f32,
    inv_c_lo: f32,
    inv_d_lo: f32,
    inv_e_lo: f32,
    inv_f_lo: f32,
    xmin: f32,
    xmax: f32,
    ymin: f32,
    ymax: f32,
    width: u32,
    height: u32,
    x0: u32,
    y0: u32,
    _pad0: u32,
    _pad1: u32,
}

impl CompiledPs4 {
    /// Estimate whether GPU dispatch is worthwhile (large enough loop / op count to easily beat
    /// ~15 ms Metal shader compile time). Pure algebraic deep `Repeat` shaders (e.g. chaotic fractals)
    /// prefer the 64-lane SIMD exact IEEE-754 `f64` CPU VM; deep loops with transcendental ops
    /// (`sin`/`cos`/`ln`/`exp` inside a deep loop, e.g. `firmamento`) use Metal GPU SFUs!
    pub fn should_use_gpu(&self, num_pixels: usize) -> bool {
        // `A3-ALTO-13`: float-mode TableLoops lose precision in `f32` GPU; run them in exact `f64` on CPU!
        if self
            .stmts
            .iter()
            .any(|st| matches!(st, Stmt::TableLoop { integer_mode: false, .. }))
        {
            return false;
        }
        let has_deep_repeat = self
            .stmts
            .iter()
            .any(|st| matches!(st, Stmt::Repeat { count, .. } if *count >= 100));
        let has_transcendental_repeat = self.stmts.iter().any(|st| {
            matches!(st, Stmt::Repeat { count, body } if *count >= 100 && stmts_have_transcendental(body))
        });
        if has_deep_repeat && !has_transcendental_repeat {
            return false;
        }
        let mut work_per_px = 0u64;
        for s in &self.stmts {
            work_per_px += stmt_cost(s);
        }
        work_per_px.saturating_mul(num_pixels as u64) >= 40_000_000
    }

    /// Generate MSL compute shader + packed table buffer, execute on Apple GPU, and return
    /// `[out0, out1, out2, valid]` per pixel over `[x0..x1) × [y0..y1)`.
    /// If the specialized MSL source would exceed 64 KB (large non-rerolled PS4 program),
    /// automatically lowers to a compact register bytecode executed by a fixed-size Metal GPU VM
    /// kernel (~15 ms constant compile time regardless of program length!).
    pub fn eval_grid_metal(
        &self,
        inv_mat: Matrix,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
    ) -> Option<Vec<[f32; 4]>> {
        if self.num_inputs != 2 || self.num_outputs > 3 || self.num_regs > 64 {
            return None;
        }
        let mut table_data: Vec<[i32; 4]> = Vec::new();
        let msl = match self.emit_msl(&mut table_data) {
            Some(src) if src.len() <= 64_000 => src,
            _ => {
                // Specialized MSL too large or unsupported: lower to GPU Register-Bytecode VM!
                table_data.clear();
                self.emit_gpu_bytecode(&mut table_data)?
            }
        };

        let split_df = |v: f64| -> (f32, f32) {
            let hi = v as f32;
            let lo = (v - hi as f64) as f32;
            (hi, lo)
        };
        let (inv_a, inv_a_lo) = split_df(inv_mat.0[0]);
        let (inv_b, inv_b_lo) = split_df(inv_mat.0[1]);
        let (inv_c, inv_c_lo) = split_df(inv_mat.0[2]);
        let (inv_d, inv_d_lo) = split_df(inv_mat.0[3]);
        let (inv_e, inv_e_lo) = split_df(inv_mat.0[4]);
        let (inv_f, inv_f_lo) = split_df(inv_mat.0[5]);
        let params = MetalShadeParams {
            inv_a,
            inv_b,
            inv_c,
            inv_d,
            inv_e,
            inv_f,
            inv_a_lo,
            inv_b_lo,
            inv_c_lo,
            inv_d_lo,
            inv_e_lo,
            inv_f_lo,
            xmin: self.domain[0].0 as f32,
            xmax: self.domain[0].1 as f32,
            ymin: self.domain[1].0 as f32,
            ymax: self.domain[1].1 as f32,
            width: bw as u32,
            height: bh as u32,
            x0: x0 as u32,
            y0: y0 as u32,
            _pad0: 0,
            _pad1: 0,
        };

        let pbytes = unsafe {
            std::slice::from_raw_parts(
                (&params as *const MetalShadeParams) as *const u8,
                std::mem::size_of::<MetalShadeParams>(),
            )
        };
        let tbytes = unsafe {
            std::slice::from_raw_parts(
                table_data.as_ptr() as *const u8,
                table_data.len() * std::mem::size_of::<[i32; 4]>(),
            )
        };

        crate::function::metal::run_compute_shader(&msl, bw, bh, pbytes, tbytes).ok()
    }

    /// Lower arbitrary `CompiledPs4` IR into a flat 16-byte register-bytecode stream (`[i32; 4]` per inst)
    /// executed by a fixed-size ~100-line Metal GPU compute kernel (`ps4_shade`).
    /// Compiles in constant ~15 ms even for 500,000-instruction PostScript functions!
    fn emit_gpu_bytecode(&self, code: &mut Vec<[i32; 4]>) -> Option<String> {
        // Opcodes (packed in inst[0]: op = inst[0] & 0xFF, dst = (inst[0]>>8)&0xFF, a = (inst[0]>>16)&0xFF, b = (inst[0]>>24)&0xFF)
        // inst[1] = f32 bits (for CONST) or jump target pc or loop count; inst[2] = aux
        const OP_CONST: u32 = 1;
        const OP_MOV: u32 = 2;
        const OP_UN_ABS: u32 = 10;
        const OP_UN_NEG: u32 = 11;
        const OP_UN_SQRT: u32 = 12;
        const OP_UN_SIN: u32 = 13;
        const OP_UN_COS: u32 = 14;
        const OP_UN_LN: u32 = 15;
        const OP_UN_LOG: u32 = 16;
        const OP_UN_FLOOR: u32 = 17;
        const OP_UN_CEIL: u32 = 18;
        const OP_UN_ROUND: u32 = 19;
        const OP_UN_TRUNC: u32 = 20;
        const OP_UN_NOT: u32 = 21;
        const OP_BIN_ADD: u32 = 30;
        const OP_BIN_SUB: u32 = 31;
        const OP_BIN_MUL: u32 = 32;
        const OP_BIN_DIV: u32 = 33;
        const OP_BIN_IDIV: u32 = 34;
        const OP_BIN_MOD: u32 = 35;
        const OP_BIN_EXP: u32 = 36;
        const OP_BIN_ATAN: u32 = 37;
        const OP_BIN_EQ: u32 = 38;
        const OP_BIN_NE: u32 = 39;
        const OP_BIN_LT: u32 = 40;
        const OP_BIN_LE: u32 = 41;
        const OP_BIN_GT: u32 = 42;
        const OP_BIN_GE: u32 = 43;
        const OP_BIN_AND: u32 = 44;
        const OP_BIN_OR: u32 = 45;
        const OP_BIN_XOR: u32 = 46;
        const OP_BIN_SHL: u32 = 47;
        const OP_JZ: u32 = 60;
        const OP_JMP: u32 = 61;
        const OP_HALT: u32 = 63;

        #[inline]
        fn pack(op: u32, dst: u8, a: u8, b: u8, imm: i32) -> [i32; 4] {
            let hdr = (op & 0xFF) | ((dst as u32) << 8) | ((a as u32) << 16) | ((b as u32) << 24);
            [hdr as i32, imm, 0, 0]
        }

        const MAX_VM_REGS: u8 = 96;
        let base_tmp = self.num_regs as u8;
        if base_tmp + 16 > MAX_VM_REGS {
            return None;
        }

        fn lower_expr(
            e: &Expr,
            row: Option<&[i32; 4]>,
            next_tmp: &mut u8,
            code: &mut Vec<[i32; 4]>,
        ) -> Option<u8> {
            match e {
                Expr::Reg(r) if *r >= PARAM_BASE => {
                    let v = row?[(*r - PARAM_BASE + 1) as usize] as f32;
                    let d = *next_tmp;
                    if d >= MAX_VM_REGS { return None; }
                    *next_tmp += 1;
                    code.push(pack(OP_CONST, d, 0, 0, v.to_bits() as i32));
                    Some(d)
                }
                Expr::Reg(r) => {
                    if *r >= MAX_VM_REGS as u16 { return None; }
                    Some(*r as u8)
                }
                Expr::Const(c) => {
                    let d = *next_tmp;
                    if d >= MAX_VM_REGS { return None; }
                    *next_tmp += 1;
                    code.push(pack(OP_CONST, d, 0, 0, (*c as f32).to_bits() as i32));
                    Some(d)
                }
                Expr::Unary(op, a) => {
                    let ra = lower_expr(a, row, next_tmp, code)?;
                    let d = *next_tmp;
                    if d >= MAX_VM_REGS { return None; }
                    *next_tmp += 1;
                    let opc = match op {
                        UnOp::Abs => OP_UN_ABS,
                        UnOp::Neg => OP_UN_NEG,
                        UnOp::Sqrt => OP_UN_SQRT,
                        UnOp::Sin => OP_UN_SIN,
                        UnOp::Cos => OP_UN_COS,
                        UnOp::Ln => OP_UN_LN,
                        UnOp::Log => OP_UN_LOG,
                        UnOp::Floor => OP_UN_FLOOR,
                        UnOp::Ceil => OP_UN_CEIL,
                        UnOp::Round => OP_UN_ROUND,
                        UnOp::Trunc => OP_UN_TRUNC,
                        UnOp::Not => OP_UN_NOT,
                        UnOp::BitNot => return None,
                    };
                    code.push(pack(opc, d, ra, 0, 0));
                    Some(d)
                }
                Expr::Binary(op, a, b) => {
                    let ra = lower_expr(a, row, next_tmp, code)?;
                    let rb = lower_expr(b, row, next_tmp, code)?;
                    let d = *next_tmp;
                    if d >= MAX_VM_REGS { return None; }
                    *next_tmp += 1;
                    let opc = match op {
                        BinOp::Add => OP_BIN_ADD,
                        BinOp::Sub => OP_BIN_SUB,
                        BinOp::Mul => OP_BIN_MUL,
                        BinOp::Div => OP_BIN_DIV,
                        BinOp::Idiv => OP_BIN_IDIV,
                        BinOp::Mod => OP_BIN_MOD,
                        BinOp::Exp => OP_BIN_EXP,
                        BinOp::Atan => OP_BIN_ATAN,
                        BinOp::Eq => OP_BIN_EQ,
                        BinOp::Ne => OP_BIN_NE,
                        BinOp::Lt => OP_BIN_LT,
                        BinOp::Le => OP_BIN_LE,
                        BinOp::Gt => OP_BIN_GT,
                        BinOp::Ge => OP_BIN_GE,
                        BinOp::And => OP_BIN_AND,
                        BinOp::Or => OP_BIN_OR,
                        BinOp::Xor => OP_BIN_XOR,
                        BinOp::Bitshift => OP_BIN_SHL,
                    };
                    code.push(pack(opc, d, ra, rb, 0));
                    Some(d)
                }
            }
        }

        fn lower_stmts(
            stmts: &[Stmt],
            base_tmp: u8,
            code: &mut Vec<[i32; 4]>,
        ) -> Option<()> {
            for st in stmts {
                if code.len() > 2_000_000 {
                    return None;
                }
                match st {
                    Stmt::Assign(assigns) => {
                        let mut nt = base_tmp;
                        let mut srcs = Vec::with_capacity(assigns.len());
                        for (_, e) in assigns {
                            srcs.push(lower_expr(e, None, &mut nt, code)?);
                        }
                        for (k, (r, _)) in assigns.iter().enumerate() {
                            code.push(pack(OP_MOV, *r as u8, srcs[k], 0, 0));
                        }
                    }
                    Stmt::If { cond, then_body, else_body } => {
                        let mut nt = base_tmp;
                        let rc = lower_expr(cond, None, &mut nt, code)?;
                        let jz_idx = code.len();
                        code.push(pack(OP_JZ, 0, rc, 0, 0));
                        lower_stmts(then_body, base_tmp, code)?;
                        if else_body.is_empty() {
                            code[jz_idx][1] = code.len() as i32;
                        } else {
                            let jmp_idx = code.len();
                            code.push(pack(OP_JMP, 0, 0, 0, 0));
                            code[jz_idx][1] = code.len() as i32;
                            lower_stmts(else_body, base_tmp, code)?;
                            code[jmp_idx][1] = code.len() as i32;
                        }
                    }
                    Stmt::Repeat { count, body } => {
                        // Use a dedicated counter temp register if nested, or emit simple counted loop
                        let cnt_reg = base_tmp;
                        let one_reg = base_tmp + 1;
                        let cond_reg = base_tmp + 2;
                        if cond_reg + 8 >= MAX_VM_REGS { return None; }
                        code.push(pack(OP_CONST, cnt_reg, 0, 0, (*count as f32).to_bits() as i32));
                        code.push(pack(OP_CONST, one_reg, 0, 0, 1.0f32.to_bits() as i32));
                        let loop_start = code.len();
                        code.push(pack(OP_BIN_GT, cond_reg, cnt_reg, one_reg, 0)); // placeholder fixed below
                        // Actually test cnt_reg > 0
                        let zero_reg = base_tmp + 3;
                        code.pop();
                        code.push(pack(OP_CONST, zero_reg, 0, 0, 0.0f32.to_bits() as i32));
                        let head = code.len();
                        code.push(pack(OP_BIN_GT, cond_reg, cnt_reg, zero_reg, 0));
                        let jz_idx = code.len();
                        code.push(pack(OP_JZ, 0, cond_reg, 0, 0));
                        lower_stmts(body, base_tmp + 4, code)?;
                        code.push(pack(OP_BIN_SUB, cnt_reg, cnt_reg, one_reg, 0));
                        code.push(pack(OP_JMP, 0, 0, 0, head as i32));
                        code[jz_idx][1] = code.len() as i32;
                        let _ = loop_start;
                    }
                    Stmt::TableLoop { skeletons, rows, .. } => {
                        for row in rows {
                            let sk = &skeletons[row[0] as usize];
                            let mut nt = base_tmp;
                            let mut srcs = Vec::with_capacity(sk.len());
                            for (_, e) in sk {
                                srcs.push(lower_expr(e, Some(row), &mut nt, code)?);
                            }
                            for (k, (r, _)) in sk.iter().enumerate() {
                                code.push(pack(OP_MOV, *r as u8, srcs[k], 0, 0));
                            }
                        }
                    }
                }
            }
            Some(())
        }

        lower_stmts(&self.stmts, base_tmp, code)?;
        code.push(pack(OP_HALT, 0, 0, 0, 0));

        let mut s = String::with_capacity(4096);
        s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        s.push_str("struct Params {\n  float inv_a, inv_b, inv_c, inv_d, inv_e, inv_f;\n  float inv_a_lo, inv_b_lo, inv_c_lo, inv_d_lo, inv_e_lo, inv_f_lo;\n  float xmin, xmax, ymin, ymax;\n  uint width, height, x0, y0, pad0, pad1;\n};\n");
        s.push_str("kernel void ps4_shade(constant Params& P [[buffer(0)]], device float4* OUT [[buffer(1)]], device const int4* CODE [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {\n");
        s.push_str("  if (gid.x >= P.width || gid.y >= P.height) return;\n");
        s.push_str("  uint idx = gid.y * P.width + gid.x;\n");
        s.push_str("  float px = float(P.x0 + gid.x) + 0.5f, py = float(P.y0 + gid.y) + 0.5f;\n");
        s.push_str("  float dx = P.inv_a * px + P.inv_c * py + P.inv_e;\n");
        s.push_str("  float dy = P.inv_b * px + P.inv_d * py + P.inv_f;\n");
        s.push_str("  if (dx < P.xmin || dx > P.xmax || dy < P.ymin || dy > P.ymax) { OUT[idx] = float4(0.0f); return; }\n");
        s.push_str("  float R[96]; for (uint k = 0; k < 96; ++k) R[k] = 0.0f;\n");
        s.push_str("  R[0] = dx; R[1] = dy;\n");
        s.push_str("  uint pc = 0;\n");
        s.push_str("  bool finished = false;\n");
        s.push_str("  for (uint step = 0; step < 4000000u; ++step) {\n");
        s.push_str("    int4 ins = CODE[pc++];\n");
        s.push_str("    uint h = uint(ins.x);\n");
        s.push_str("    uint op = h & 0xFFu, d = (h >> 8) & 0xFFu, a = (h >> 16) & 0xFFu, b = (h >> 24) & 0xFFu;\n");
        s.push_str("    switch (op) {\n");
        s.push_str("      case 1u: R[d] = as_type<float>(ins.y); break;\n");
        s.push_str("      case 2u: R[d] = R[a]; break;\n");
        s.push_str("      case 10u: R[d] = fabs(R[a]); break;\n");
        s.push_str("      case 11u: R[d] = -R[a]; break;\n");
        s.push_str("      case 12u: R[d] = sqrt(max(R[a], 0.0f)); break;\n");
        s.push_str("      case 13u: R[d] = sin(R[a] * 0.017453292519943295f); break;\n");
        s.push_str("      case 14u: R[d] = cos(R[a] * 0.017453292519943295f); break;\n");
        s.push_str("      case 15u: R[d] = log(R[a]); break;\n");
        s.push_str("      case 16u: R[d] = log10(R[a]); break;\n");
        s.push_str("      case 17u: R[d] = floor(R[a]); break;\n");
        s.push_str("      case 18u: R[d] = ceil(R[a]); break;\n");
        s.push_str("      case 19u: R[d] = floor(R[a] + 0.5f); break;\n");
        s.push_str("      case 20u: R[d] = trunc(R[a]); break;\n");
        s.push_str("      case 21u: R[d] = (R[a] == 0.0f) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 30u: R[d] = R[a] + R[b]; break;\n");
        s.push_str("      case 31u: R[d] = R[a] - R[b]; break;\n");
        s.push_str("      case 32u: R[d] = R[a] * R[b]; break;\n");
        s.push_str("      case 33u: R[d] = R[a] / R[b]; break;\n");
        s.push_str("      case 34u: { int ai = int(R[a]), bi = int(R[b]); R[d] = (bi != 0 && !(ai == INT_MIN && bi == -1)) ? float(ai / bi) : 0.0f; break; }\n");
        s.push_str("      case 35u: { int ai = int(R[a]), bi = int(R[b]); R[d] = (bi != 0 && !(ai == INT_MIN && bi == -1)) ? float(ai % bi) : 0.0f; break; }\n");
        s.push_str("      case 36u: R[d] = pow(R[a], R[b]); break;\n");
        s.push_str("      case 37u: { float ang = atan2(R[a], R[b]) * 57.2957795f; R[d] = ang < 0.0f ? ang + 360.0f : ang; break; }\n");
        s.push_str("      case 38u: R[d] = (R[a] == R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 39u: R[d] = (R[a] != R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 40u: R[d] = (R[a] < R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 41u: R[d] = (R[a] <= R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 42u: R[d] = (R[a] > R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 43u: R[d] = (R[a] >= R[b]) ? 1.0f : 0.0f; break;\n");
        s.push_str("      case 44u: R[d] = float(int(R[a]) & int(R[b])); break;\n");
        s.push_str("      case 45u: R[d] = float(int(R[a]) | int(R[b])); break;\n");
        s.push_str("      case 46u: R[d] = float(int(R[a]) ^ int(R[b])); break;\n");
        s.push_str("      case 47u: { int sh = int(R[b]); R[d] = (sh >= 0 && sh < 32) ? float(int(uint(int(R[a])) << uint(sh))) : ((sh < 0 && sh > -32) ? float(int(uint(int(R[a])) >> uint(-sh))) : 0.0f); break; }\n");
        s.push_str("      case 60u: if (R[a] == 0.0f) pc = uint(ins.y); break;\n");
        s.push_str("      case 61u: pc = uint(ins.y); break;\n");
        s.push_str("      default: finished = true; step = 4000000u; break;\n");
        s.push_str("    }\n  }\n");
        s.push_str("  if (!finished) { OUT[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f); return; }\n");
        for (i, &or) in self.out_regs.iter().enumerate() {
            let (r0, r1) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
            let (lo, hi) = if r0 <= r1 { (r0, r1) } else { (r1, r0) };
            let _ = writeln!(s, "  float o{i} = clamp(R[{or}], {lo:.9}f, {hi:.9}f);");
        }
        for i in self.out_regs.len()..3 {
            let _ = writeln!(s, "  float o{i} = 0.0f;");
        }
        s.push_str("  OUT[idx] = float4(o0, o1, o2, 1.0f);\n}\n");
        Some(s)
    }

    fn emit_msl(&self, table_out: &mut Vec<[i32; 4]>) -> Option<String> {
        let has_repeat = self.stmts.iter().any(|st| matches!(st, Stmt::Repeat { count, .. } if *count >= 100));
        let has_table = self.stmts.iter().any(|st| matches!(st, Stmt::TableLoop { .. }));
        if has_repeat && !has_table {
            if let Some(df_src) = self.emit_msl_double_float() {
                return Some(df_src);
            }
        }
        let mut s = String::with_capacity(4096);
        s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
        s.push_str("struct Params {\n");
        s.push_str("  float inv_a, inv_b, inv_c, inv_d, inv_e, inv_f;\n");
        s.push_str("  float inv_a_lo, inv_b_lo, inv_c_lo, inv_d_lo, inv_e_lo, inv_f_lo;\n");
        s.push_str("  float xmin, xmax, ymin, ymax;\n");
        s.push_str("  uint width, height, x0, y0, pad0, pad1;\n");
        s.push_str("};\n");
        s.push_str("inline float ps_sin(float deg) { return sin(deg * 0.017453292519943295f); }\n");
        s.push_str("inline float ps_cos(float deg) { return cos(deg * 0.017453292519943295f); }\n");
        s.push_str("inline float ps_atan(float y, float x) { float a = atan2(y, x) * 57.2957795f; return a < 0.0f ? a + 360.0f : a; }\n");
        s.push_str("inline float ps_mod(float a, float b) { int ai = int(a), bi = int(b); return (bi != 0 && !(ai == INT_MIN && bi == -1)) ? float(ai % bi) : 0.0f; }\n");
        s.push_str("inline float ps_idiv(float a, float b) { int ai = int(a), bi = int(b); return (bi != 0 && !(ai == INT_MIN && bi == -1)) ? float(ai / bi) : 0.0f; }\n");
        s.push_str("inline float ps_bitshift(float a, float b) { int sh = int(b); return (sh >= 0 && sh < 32) ? float(int(uint(int(a)) << uint(sh))) : ((sh < 0 && sh > -32) ? float(int(uint(int(a)) >> uint(-sh))) : 0.0f); }\n");
        s.push_str("kernel void ps4_shade(\n");
        s.push_str("  constant Params& P [[buffer(0)]],\n");
        s.push_str("  device float4* OUT [[buffer(1)]],\n");
        s.push_str("  device const int4* TBL [[buffer(2)]],\n");
        s.push_str("  uint2 gid [[thread_position_in_grid]]) {\n");
        s.push_str("  if (gid.x >= P.width || gid.y >= P.height) return;\n");
        s.push_str("  uint idx = gid.y * P.width + gid.x;\n");
        s.push_str("  float px = float(P.x0 + gid.x) + 0.5f;\n");
        s.push_str("  float py = float(P.y0 + gid.y) + 0.5f;\n");
        s.push_str("  float dx = P.inv_a * px + P.inv_c * py + P.inv_e;\n");
        s.push_str("  float dy = P.inv_b * px + P.inv_d * py + P.inv_f;\n");
        s.push_str("  if (dx < P.xmin || dx > P.xmax || dy < P.ymin || dy > P.ymax) {\n");
        s.push_str("    OUT[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f); return;\n");
        s.push_str("  }\n");

        for r in 0..self.num_regs {
            let _ = writeln!(s, "  float r{r} = 0.0f;");
        }
        s.push_str("  r0 = dx; r1 = dy;\n");

        let mut loop_id = 0usize;
        for st in &self.stmts {
            emit_msl_stmt(st, &mut s, table_out, &mut loop_id, "  ")?;
        }

        for (i, &or) in self.out_regs.iter().enumerate() {
            let (r0, r1) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
            let (lo, hi) = if r0 <= r1 { (r0, r1) } else { (r1, r0) };
            let _ = writeln!(s, "  float o{i} = clamp(r{or}, {lo:.9}f, {hi:.9}f);");
        }
        for i in self.out_regs.len()..3 {
            let _ = writeln!(s, "  float o{i} = 0.0f;");
        }
        s.push_str("  OUT[idx] = float4(o0, o1, o2, 1.0f);\n}\n");
        Some(s)
    }

    /// Emit 48-bit IEEE Dekker/Knuth Double-Float (`float2`) Metal compute kernel for deep
    /// iterative floating-point shaders (`oraculo`, `firmamento`): eliminates f32 fractal drift!
    fn emit_msl_double_float(&self) -> Option<String> {
        let mut s = String::with_capacity(6144);
        s.push_str("// SOLSTICE_PRECISE_FP\n#include <metal_stdlib>\nusing namespace metal;\n");
        s.push_str("struct Params {\n");
        s.push_str("  float inv_a, inv_b, inv_c, inv_d, inv_e, inv_f;\n");
        s.push_str("  float inv_a_lo, inv_b_lo, inv_c_lo, inv_d_lo, inv_e_lo, inv_f_lo;\n");
        s.push_str("  float xmin, xmax, ymin, ymax;\n");
        s.push_str("  uint width, height, x0, y0, pad0, pad1;\n");
        s.push_str("};\n");
        s.push_str("inline float2 df_make(float hi, float lo) { return float2(hi, lo); }\n");
        s.push_str("inline float2 df_from(float a) { return float2(a, 0.0f); }\n");
        s.push_str("inline float2 df_add(float2 a, float2 b) {\n");
        s.push_str("  float s = a.x + b.x; float bb = s - a.x;\n");
        s.push_str("  float e = (a.x - (s - bb)) + (b.x - bb) + a.y + b.y;\n");
        s.push_str("  float z = s + e; return float2(z, e - (z - s));\n");
        s.push_str("}\n");
        s.push_str("inline float2 df_sub(float2 a, float2 b) { return df_add(a, float2(-b.x, -b.y)); }\n");
        s.push_str("inline float2 df_mul(float2 a, float2 b) {\n");
        s.push_str("  float p = a.x * b.x;\n");
        s.push_str("  float e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;\n");
        s.push_str("  float z = p + e; return float2(z, e - (z - p));\n");
        s.push_str("}\n");
        s.push_str("inline float2 df_div(float2 a, float2 b) {\n");
        s.push_str("  if (b.x == 0.0f && b.y == 0.0f) return float2(0.0f, 0.0f);\n");
        s.push_str("  float q1 = a.x / b.x;\n");
        s.push_str("  float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));\n");
        s.push_str("  float q2 = r.x / b.x;\n");
        s.push_str("  float z = q1 + q2; return float2(z, q2 - (z - q1));\n");
        s.push_str("}\n");
        s.push_str("inline float2 df_neg(float2 a) { return float2(-a.x, -a.y); }\n");
        s.push_str("inline float2 df_abs(float2 a) { return (a.x < 0.0f || (a.x == 0.0f && a.y < 0.0f)) ? float2(-a.x, -a.y) : a; }\n");
        s.push_str("inline float2 df_sqrt(float2 a) {\n");
        s.push_str("  if (a.x <= 0.0f) return float2(0.0f, 0.0f);\n");
        s.push_str("  float x = sqrt(a.x);\n");
        s.push_str("  float2 r = df_sub(a, df_mul(float2(x, 0.0f), float2(x, 0.0f)));\n");
        s.push_str("  float e = r.x / (2.0f * x);\n");
        s.push_str("  float z = x + e; return float2(z, e - (z - x));\n");
        s.push_str("}\n");
        s.push_str("inline float df_cmp_val(float2 a, float2 b) { float d = a.x - b.x; return d != 0.0f ? d : (a.y - b.y); }\n");
        s.push_str("inline float2 df_sin(float2 deg) { return float2(sin((deg.x + deg.y) * 0.017453292519943295f), 0.0f); }\n");
        s.push_str("inline float2 df_cos(float2 deg) { return float2(cos((deg.x + deg.y) * 0.017453292519943295f), 0.0f); }\n");
        s.push_str("kernel void ps4_shade(\n");
        s.push_str("  constant Params& P [[buffer(0)]],\n");
        s.push_str("  device float4* OUT [[buffer(1)]],\n");
        s.push_str("  device const int4* TBL [[buffer(2)]],\n");
        s.push_str("  uint2 gid [[thread_position_in_grid]]) {\n");
        s.push_str("  (void)TBL;\n");
        s.push_str("  if (gid.x >= P.width || gid.y >= P.height) return;\n");
        s.push_str("  uint idx = gid.y * P.width + gid.x;\n");
        s.push_str("  float2 px = df_from(float(P.x0 + gid.x) + 0.5f);\n");
        s.push_str("  float2 py = df_from(float(P.y0 + gid.y) + 0.5f);\n");
        s.push_str("  float2 dx = df_add(df_add(df_mul(df_make(P.inv_a, P.inv_a_lo), px), df_mul(df_make(P.inv_c, P.inv_c_lo), py)), df_make(P.inv_e, P.inv_e_lo));\n");
        s.push_str("  float2 dy = df_add(df_add(df_mul(df_make(P.inv_b, P.inv_b_lo), px), df_mul(df_make(P.inv_d, P.inv_d_lo), py)), df_make(P.inv_f, P.inv_f_lo));\n");
        s.push_str("  if (dx.x < P.xmin || dx.x > P.xmax || dy.x < P.ymin || dy.x > P.ymax) {\n");
        s.push_str("    OUT[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f); return;\n");
        s.push_str("  }\n");
        for r in 0..self.num_regs {
            let _ = writeln!(s, "  float2 r{r} = float2(0.0f, 0.0f);");
        }
        s.push_str("  r0 = dx; r1 = dy;\n");
        let mut loop_id = 0usize;
        for st in &self.stmts {
            emit_msl_df_stmt(st, &mut s, &mut loop_id, "  ")?;
        }
        for (i, &or) in self.out_regs.iter().enumerate() {
            let (r0, r1) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
            let (lo, hi) = if r0 <= r1 { (r0, r1) } else { (r1, r0) };
            let _ = writeln!(s, "  float o{i} = clamp(r{or}.x + r{or}.y, {lo:.9}f, {hi:.9}f);");
        }
        for i in self.out_regs.len()..3 {
            let _ = writeln!(s, "  float o{i} = 0.0f;");
        }
        s.push_str("  OUT[idx] = float4(o0, o1, o2, 1.0f);\n}\n");
        Some(s)
    }

    /// Arbitrary N-channel (`1..=8`, e.g. 4-channel `DeviceCMYK`) exact `f64` CPU evaluation (`A3-CRIT-04`).
    /// Output layout: stride `n_out + 1` floats per pixel (`[ch0, ..., ch_{n_out-1}, valid_alpha]`).
    pub fn eval_grid_cpu_n(
        &self,
        inv_map: crate::render::state::TwoStepInv,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        n_out: usize,
    ) -> Vec<f32> {
        let stride = n_out + 1;
        let n_threads = crate::pool::available_threads().min(bh.max(1));
        let mut out = vec![0.0f32; bw * bh * stride];
        let rows_per = if n_threads > 1 && bh >= n_threads * 4 {
            4
        } else {
            (bh + n_threads - 1) / n_threads
        };
        crate::pool::parallel_chunks_mut(&mut out, rows_per * bw * stride, |tid, chunk| {
            let row_start = tid * rows_per;
            let row_count = chunk.len() / (bw * stride);
            let mut regs = vec![0.0f64; self.num_regs.max(4)];
            let mut tmp = vec![0.0f64; self.num_regs.max(32)];
            for dy_i in 0..row_count {
                let py = (y0 + row_start + dy_i) as f64 + 0.5;
                for dx_i in 0..bw {
                    let px = (x0 + dx_i) as f64 + 0.5;
                    let (dx, dy) = inv_map.apply(px, py);
                    if dx < self.domain[0].0
                        || dx > self.domain[0].1
                        || dy < self.domain[1].0
                        || dy > self.domain[1].1
                    {
                        continue;
                    }
                    regs[0] = dx;
                    regs[1] = dy;
                    for r in 2..regs.len() {
                        regs[r] = 0.0;
                    }
                    exec_stmts_cpu(&self.stmts, &mut regs, &mut tmp);
                    let base = (dy_i * bw + dx_i) * stride;
                    for i in 0..n_out {
                        if let Some(&or) = self.out_regs.get(i) {
                            let (lo, hi) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
                            let v = regs[or as usize];
                            chunk[base + i] = if v.is_finite() {
                                crate::function::clamp_unordered(v, lo, hi) as f32
                            } else {
                                0.0
                            };
                        }
                    }
                    chunk[base + n_out] = 1.0;
                }
            }
        });
        out
    }

    /// Multithreaded CPU evaluation in exact IEEE-754 `f64` across all CPU cores!
    /// Lowers straight-line / conditional / `Repeat` IR into an L1-resident 64-lane SIMD-batched
    /// flat `f64` register VM with stream compaction, hoisted constant pool, CSE, and sound
    /// bit-exact Brent cycle detection.
    pub fn eval_grid_cpu(
        &self,
        inv_map: crate::render::state::TwoStepInv,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
    ) -> Vec<[f32; 4]> {
        let n_threads = crate::pool::available_threads().min(bh.max(1));
        let mut out = vec![[0.0f32; 4]; bw * bh];
        let rows_per = if n_threads > 1 && bh >= n_threads * 4 {
            4
        } else {
            (bh + n_threads - 1) / n_threads
        };

        if let Some(flat_prog) = compile_flat_f64(&self.stmts, self.num_regs, &self.out_regs) {
            let prog_ref = &flat_prog;
            let num_live = self.num_regs.min(64);
            let num_slots = prog_ref.num_slots;
            let dom_x0 = self.domain[0].0;
            let dom_x1 = self.domain[0].1;
            let dom_y0 = self.domain[1].0;
            let dom_y1 = self.domain[1].1;
            crate::pool::parallel_chunks_mut(&mut out, rows_per * bw, |tid, chunk| {
                let row_start = tid * rows_per;
                let row_count = chunk.len() / bw;
                let mut regs_buf = [[0.0f64; FLAT_W]; 64];
                let mut scratch_buf = [[0.0f64; FLAT_W]; 64];
                let regs = &mut regs_buf[..num_slots];
                let scratch = &mut scratch_buf[..num_slots];
                // Initialize hoisted constant pool ONCE per strip (both main and loop buffers)!
                for (ci, &cv) in prog_ref.consts.iter().enumerate() {
                    let slot = prog_ref.const_base as usize + ci;
                    regs[slot] = [cv; FLAT_W];
                    scratch[slot] = [cv; FLAT_W];
                }
                for dy_i in 0..row_count {
                    let py = (y0 + row_start + dy_i) as f64 + 0.5;
                    let row_off = dy_i * bw;
                    let mut dx_i = 0usize;
                    while dx_i < bw {
                        let lanes = (bw - dx_i).min(FLAT_W);
                        let mut init_mask = 0u64;
                        for l in 0..lanes {
                            let px = (x0 + dx_i + l) as f64 + 0.5;
                            let (dx, dy) = inv_map.apply(px, py);
                            if dx >= dom_x0 && dx <= dom_x1 && dy >= dom_y0 && dy <= dom_y1 {
                                regs[0][l] = dx;
                                regs[1][l] = dy;
                                init_mask |= 1u64 << l;
                            } else {
                                regs[0][l] = 0.0;
                                regs[1][l] = 0.0;
                            }
                        }
                        if init_mask != 0 {
                            for l in lanes..FLAT_W {
                                regs[0][l] = 0.0;
                                regs[1][l] = 0.0;
                            }
                            for r in 2..num_live {
                                regs[r] = [0.0f64; FLAT_W];
                            }
                            exec_flat_stmts_64(
                                &prog_ref.stmts,
                                &prog_ref.ops,
                                regs,
                                scratch,
                                num_live,
                                init_mask,
                            );
                            for l in 0..lanes {
                                if (init_mask & (1u64 << l)) == 0 {
                                    continue;
                                }
                                let mut res = [0.0f32, 0.0, 0.0, 1.0];
                                for (i, &or) in self.out_regs.iter().enumerate().take(3) {
                                    let (lo, hi) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
                                    let v = regs[or as usize][l];
                                    res[i] = if v.is_finite() {
                                        crate::function::clamp_unordered(v, lo, hi) as f32
                                    } else {
                                        0.0
                                    };
                                }
                                chunk[row_off + dx_i + l] = res;
                            }
                        }
                        dx_i += FLAT_W;
                    }
                }
            });
            return out;
        }

        crate::pool::parallel_chunks_mut(&mut out, rows_per * bw, |tid, chunk| {
            let row_start = tid * rows_per;
            let row_count = chunk.len() / bw;
            {
                    let mut regs = vec![0.0f64; self.num_regs.max(4)];
                    let mut tmp = vec![0.0f64; self.num_regs.max(32)];
                    for dy_i in 0..row_count {
                        let py = (y0 + row_start + dy_i) as f64 + 0.5;
                        for dx_i in 0..bw {
                            let px = (x0 + dx_i) as f64 + 0.5;
                            let (dx, dy) = inv_map.apply(px, py);
                            if dx < self.domain[0].0
                                || dx > self.domain[0].1
                                || dy < self.domain[1].0
                                || dy > self.domain[1].1
                            {
                                continue;
                            }
                            regs[0] = dx;
                            regs[1] = dy;
                            for r in 2..regs.len() {
                                regs[r] = 0.0;
                            }
                            exec_stmts_cpu(&self.stmts, &mut regs, &mut tmp);
                            let mut res = [0.0f32, 0.0, 0.0, 1.0];
                            for (i, &or) in self.out_regs.iter().enumerate().take(3) {
                                let (lo, hi) = self.range.get(i).copied().unwrap_or((0.0, 1.0));
                                let v = regs[or as usize];
                                res[i] = if v.is_finite() {
                                    crate::function::clamp_unordered(v, lo, hi) as f32
                                } else {
                                    0.0
                                };
                            }
                            chunk[dy_i * bw + dx_i] = res;
                        }
                    }
            }
        });
        out
    }
}

const FLAT_W: usize = 64;

/// Compact 4-byte arithmetic opcode for L1-resident 64-lane SIMD-batched exact `f64` execution.
/// Constants are hoisted into dedicated read-only registers once per thread!
#[derive(Clone, Copy, PartialEq, Eq)]
enum FlatOp {
    Add { dst: u8, a: u8, b: u8 },
    Sub { dst: u8, a: u8, b: u8 },
    Mul { dst: u8, a: u8, b: u8 },
    Sq { dst: u8, a: u8 },
    Div { dst: u8, a: u8, b: u8 },
    Exp { dst: u8, a: u8, b: u8 },
    AtanDeg { dst: u8, a: u8, b: u8 },
    Abs { dst: u8, a: u8 },
    Neg { dst: u8, a: u8 },
    Sqrt { dst: u8, a: u8 },
    SinDeg { dst: u8, a: u8 },
    CosDeg { dst: u8, a: u8 },
    Ln { dst: u8, a: u8 },
    Log10 { dst: u8, a: u8 },
    Floor { dst: u8, a: u8 },
    Ceil { dst: u8, a: u8 },
    Round { dst: u8, a: u8 },
    Trunc { dst: u8, a: u8 },
    Lt { dst: u8, a: u8, b: u8 },
    Le { dst: u8, a: u8, b: u8 },
    Eq { dst: u8, a: u8, b: u8 },
    Ne { dst: u8, a: u8, b: u8 },
    And { dst: u8, a: u8, b: u8 },
    Or { dst: u8, a: u8, b: u8 },
    Not { dst: u8, a: u8 },
    BitNot { dst: u8, a: u8 },
}

/// Sound bit-exact Brent cycle detection metadata for pure deterministic `Repeat` loops.
struct BrentSpec {
    state_regs: [u8; 4],
    n_state: usize,
    counters: Vec<(u8, f64)>,
}

struct GuardSpec {
    cond_start: usize,
    cond_end: usize,
    cond_src_reg: u8,
    cond_dst_reg: Option<u8>,
    then_body: Vec<FlatStmt>,
}

enum FlatStmt {
    Assign {
        op_start: usize,
        op_end: usize,
        writes: Vec<(u8, u8)>, // (dst_live_reg, src_reg)
    },
    If {
        cond_start: usize,
        cond_end: usize,
        cond_reg: u8,
        then_body: Vec<FlatStmt>,
        else_body: Vec<FlatStmt>,
    },
    RepeatGuarded {
        count: u32,
        cond_start: usize,
        cond_end: usize,
        cond_src_reg: u8,
        cond_dst_reg: Option<u8>,
        /// Fast path when `then_body` is a single `Assign`: shares CSE temps from `cond_ops`!
        body_assign: Option<(usize, usize, Vec<(u8, u8)>)>,
        then_body: Vec<FlatStmt>,
        brent: Option<BrentSpec>,
    },
    RepeatMultiIf {
        count: u32,
        guards: Vec<GuardSpec>,
        brent: Option<BrentSpec>,
    },
    RepeatPlain {
        count: u32,
        body: Vec<FlatStmt>,
    },
}

struct FlatProg {
    ops: Vec<FlatOp>,
    stmts: Vec<FlatStmt>,
    consts: Vec<f64>,
    const_base: u8,
    num_slots: usize,
}

fn expr_reads_reg(e: &Expr, target: u16) -> bool {
    match e {
        Expr::Reg(r) => *r == target,
        Expr::Const(_) => false,
        Expr::Unary(_, a) => expr_reads_reg(a, target),
        Expr::Binary(_, a, b) => expr_reads_reg(a, target) || expr_reads_reg(b, target),
    }
}

fn expr_has_transcendental(e: &Expr) -> bool {
    match e {
        Expr::Const(_) | Expr::Reg(_) => false,
        Expr::Unary(UnOp::Sin | UnOp::Cos | UnOp::Ln | UnOp::Log, _) => true,
        Expr::Unary(_, a) => expr_has_transcendental(a),
        Expr::Binary(BinOp::Exp | BinOp::Atan, _, _) => true,
        Expr::Binary(_, a, b) => expr_has_transcendental(a) || expr_has_transcendental(b),
    }
}

fn stmts_have_transcendental(stmts: &[Stmt]) -> bool {
    for st in stmts {
        match st {
            Stmt::Assign(a) => {
                if a.iter().any(|(_, e)| expr_has_transcendental(e)) {
                    return true;
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if expr_has_transcendental(cond)
                    || stmts_have_transcendental(then_body)
                    || stmts_have_transcendental(else_body)
                {
                    return true;
                }
            }
            Stmt::Repeat { body, .. } => {
                if stmts_have_transcendental(body) {
                    return true;
                }
            }
            Stmt::TableLoop { .. } => {}
        }
    }
    false
}

fn stmts_read_reg(stmts: &[Stmt], target: u16) -> bool {
    for st in stmts {
        match st {
            Stmt::Assign(a) => {
                if a.iter().any(|(_, e)| expr_reads_reg(e, target)) {
                    return true;
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if expr_reads_reg(cond, target)
                    || stmts_read_reg(then_body, target)
                    || stmts_read_reg(else_body, target)
                {
                    return true;
                }
            }
            Stmt::Repeat { body, .. } => {
                if stmts_read_reg(body, target) {
                    return true;
                }
            }
            Stmt::TableLoop { .. } => return true,
        }
    }
    false
}

fn collect_consts_expr(e: &Expr, consts: &mut Vec<f64>) {
    match e {
        Expr::Const(v) => {
            let bits = v.to_bits();
            if !consts.iter().any(|c| c.to_bits() == bits) {
                consts.push(*v);
            }
        }
        Expr::Reg(_) => {}
        Expr::Unary(_, a) => collect_consts_expr(a, consts),
        Expr::Binary(_, a, b) => {
            collect_consts_expr(a, consts);
            collect_consts_expr(b, consts);
        }
    }
}

fn collect_consts_stmts(stmts: &[Stmt], consts: &mut Vec<f64>) -> bool {
    for st in stmts {
        match st {
            Stmt::Assign(a) => {
                for (_, e) in a {
                    collect_consts_expr(e, consts);
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_consts_expr(cond, consts);
                if !collect_consts_stmts(then_body, consts) || !collect_consts_stmts(else_body, consts)
                {
                    return false;
                }
            }
            Stmt::Repeat { body, .. } => {
                if !collect_consts_stmts(body, consts) {
                    return false;
                }
            }
            Stmt::TableLoop { .. } => return false,
        }
    }
    true
}

fn compile_flat_f64(stmts: &[Stmt], num_regs: usize, out_regs: &[u16]) -> Option<FlatProg> {
    if num_regs > 32 {
        return None;
    }
    let mut consts = Vec::new();
    if !collect_consts_stmts(stmts, &mut consts) {
        return None;
    }
    if num_regs + consts.len() + 12 > 64 {
        return None;
    }
    let const_base = num_regs as u8;
    let tmp_base = (num_regs + consts.len()) as u8;
    let mut max_slot = tmp_base as usize;
    let mut ops = Vec::with_capacity(stmts.len() * 8);
    let flat_stmts = lower_flat_stmts(
        stmts,
        out_regs,
        &consts,
        const_base,
        tmp_base,
        &mut max_slot,
        &mut ops,
    )?;
    Some(FlatProg {
        ops,
        stmts: flat_stmts,
        consts,
        const_base,
        num_slots: max_slot.max(num_regs).min(64),
    })
}

/// Canonical CSE key for intra-block / cond+body temp reuse (e.g. `r3*r3` and `r4*r4` computed once!).
#[derive(Clone, Copy, PartialEq, Eq)]
enum CseKey {
    Un(u8, u8),
    Bin(u8, u8, u8),
}

fn lower_flat_expr(
    e: &Expr,
    consts: &[f64],
    const_base: u8,
    next_tmp: &mut u8,
    max_slot: &mut usize,
    cse: &mut Vec<(CseKey, u8)>,
    ops: &mut Vec<FlatOp>,
) -> Option<u8> {
    match e {
        Expr::Reg(r) if (*r as usize) < 64 => Some(*r as u8),
        Expr::Reg(_) => None,
        Expr::Const(v) => {
            let bits = v.to_bits();
            let pos = consts.iter().position(|c| c.to_bits() == bits)?;
            Some(const_base + pos as u8)
        }
        Expr::Unary(op, a) => {
            let ra = lower_flat_expr(a, consts, const_base, next_tmp, max_slot, cse, ops)?;
            let tag = *op as u8;
            let key = CseKey::Un(tag, ra);
            if let Some(&(_, r)) = cse.iter().find(|(k, _)| *k == key) {
                return Some(r);
            }
            if *next_tmp >= 64 {
                return None;
            }
            let d = *next_tmp;
            *next_tmp += 1;
            *max_slot = (*max_slot).max(*next_tmp as usize);
            let inst = match op {
                UnOp::Abs => FlatOp::Abs { dst: d, a: ra },
                UnOp::Neg => FlatOp::Neg { dst: d, a: ra },
                UnOp::Sqrt => FlatOp::Sqrt { dst: d, a: ra },
                UnOp::Sin => FlatOp::SinDeg { dst: d, a: ra },
                UnOp::Cos => FlatOp::CosDeg { dst: d, a: ra },
                UnOp::Ln => FlatOp::Ln { dst: d, a: ra },
                UnOp::Log => FlatOp::Log10 { dst: d, a: ra },
                UnOp::Floor => FlatOp::Floor { dst: d, a: ra },
                UnOp::Ceil => FlatOp::Ceil { dst: d, a: ra },
                UnOp::Round => FlatOp::Round { dst: d, a: ra },
                UnOp::Trunc => FlatOp::Trunc { dst: d, a: ra },
                UnOp::Not => FlatOp::Not { dst: d, a: ra },
                UnOp::BitNot => FlatOp::BitNot { dst: d, a: ra },
            };
            ops.push(inst);
            cse.push((key, d));
            Some(d)
        }
        Expr::Binary(op, a, b) => {
            let ra = lower_flat_expr(a, consts, const_base, next_tmp, max_slot, cse, ops)?;
            let rb = lower_flat_expr(b, consts, const_base, next_tmp, max_slot, cse, ops)?;
            let (tag, ka, kb) = match op {
                BinOp::Mul if ra == rb => (200u8, ra, ra),
                BinOp::Add | BinOp::Mul | BinOp::Eq | BinOp::Ne | BinOp::And | BinOp::Or => {
                    if rb < ra {
                        (*op as u8, rb, ra)
                    } else {
                        (*op as u8, ra, rb)
                    }
                }
                BinOp::Gt => (BinOp::Lt as u8, rb, ra),
                BinOp::Ge => (BinOp::Le as u8, rb, ra),
                _ => (*op as u8, ra, rb),
            };
            let key = CseKey::Bin(tag, ka, kb);
            if let Some(&(_, r)) = cse.iter().find(|(k, _)| *k == key) {
                return Some(r);
            }
            if *next_tmp >= 64 {
                return None;
            }
            let d = *next_tmp;
            *next_tmp += 1;
            *max_slot = (*max_slot).max(*next_tmp as usize);
            let inst = match op {
                BinOp::Add => FlatOp::Add { dst: d, a: ra, b: rb },
                BinOp::Sub => FlatOp::Sub { dst: d, a: ra, b: rb },
                BinOp::Mul if ra == rb => FlatOp::Sq { dst: d, a: ra },
                BinOp::Mul => FlatOp::Mul { dst: d, a: ra, b: rb },
                BinOp::Div => FlatOp::Div { dst: d, a: ra, b: rb },
                BinOp::Exp => FlatOp::Exp { dst: d, a: ra, b: rb },
                BinOp::Atan => FlatOp::AtanDeg { dst: d, a: ra, b: rb },
                BinOp::Lt => FlatOp::Lt { dst: d, a: ra, b: rb },
                BinOp::Le => FlatOp::Le { dst: d, a: ra, b: rb },
                BinOp::Gt => FlatOp::Lt { dst: d, a: rb, b: ra },
                BinOp::Ge => FlatOp::Le { dst: d, a: rb, b: ra },
                BinOp::Eq => FlatOp::Eq { dst: d, a: ra, b: rb },
                BinOp::Ne => FlatOp::Ne { dst: d, a: ra, b: rb },
                BinOp::And => FlatOp::And { dst: d, a: ra, b: rb },
                BinOp::Or => FlatOp::Or { dst: d, a: ra, b: rb },
                _ => return None,
            };
            ops.push(inst);
            cse.push((key, d));
            Some(d)
        }
    }
}

/// Parse a `Repeat` body into a list of pure guarded `If` steps: each guard is either
/// `If { cond, then_body, else: [] }` or `[Assign([(r, expr)]), If { cond: Reg(r), then_body, else: [] }]`
/// (handles both `oraculo` 1-guard and `firmamento` 2-guard trap loops!).
fn parse_guarded_repeat_body<'a>(
    body: &'a [Stmt],
) -> Option<Vec<(&'a Expr, Option<u16>, &'a [Stmt])>> {
    let mut guards = Vec::new();
    let mut i = 0usize;
    while i < body.len() {
        match &body[i] {
            Stmt::If {
                cond,
                then_body,
                else_body,
            } if else_body.is_empty() => {
                guards.push((cond, None, then_body.as_slice()));
                i += 1;
            }
            Stmt::Assign(a) if a.len() == 1 && i + 1 < body.len() => {
                if let Stmt::If {
                    cond: Expr::Reg(r),
                    then_body,
                    else_body,
                } = &body[i + 1]
                {
                    if a[0].0 == *r && else_body.is_empty() && !expr_reads_reg(&a[0].1, *r) {
                        guards.push((&a[0].1, Some(*r), then_body.as_slice()));
                        i += 2;
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    if guards.is_empty() {
        None
    } else {
        Some(guards)
    }
}

/// Detect whether a guarded `Repeat` loop satisfies the exact preconditions for sound bit-exact
/// Brent cycle detection (state registers dead after loop, counters purely additive & unread in loop).
fn analyze_brent(
    count: u32,
    cond_expr: &Expr,
    then_body: &[Stmt],
    after_stmts: &[Stmt],
    out_regs: &[u16],
) -> Option<BrentSpec> {
    if count < 64 || then_body.len() != 1 {
        return None;
    }
    let Stmt::Assign(assigns) = &then_body[0] else {
        return None;
    };
    let mut cand_counters: Vec<(u16, f64)> = Vec::new();
    let mut state_regs: Vec<u16> = Vec::new();
    for (r, expr) in assigns {
        let delta = match expr {
            Expr::Binary(BinOp::Add, a, b) => match (&**a, &**b) {
                (Expr::Reg(rr), Expr::Const(c)) if *rr == *r && c.is_finite() => Some(*c),
                (Expr::Const(c), Expr::Reg(rr)) if *rr == *r && c.is_finite() => Some(*c),
                _ => None,
            },
            _ => None,
        };
        if let Some(d) = delta {
            cand_counters.push((*r, d));
        } else {
            state_regs.push(*r);
        }
    }
    let mut counters: Vec<(u8, f64)> = Vec::new();
    for (cr, d) in cand_counters {
        let read_in_cond = expr_reads_reg(cond_expr, cr);
        let read_in_other = assigns
            .iter()
            .any(|(rr, e)| *rr != cr && expr_reads_reg(e, cr));
        if read_in_cond || read_in_other {
            state_regs.push(cr);
        } else {
            counters.push((cr as u8, d));
        }
    }
    if state_regs.is_empty() || state_regs.len() > 4 {
        return None;
    }
    for &sr in &state_regs {
        if stmts_read_reg(after_stmts, sr) || out_regs.contains(&sr) {
            return None;
        }
    }
    let mut arr = [0u8; 4];
    for (i, &sr) in state_regs.iter().enumerate() {
        arr[i] = sr as u8;
    }
    Some(BrentSpec {
        state_regs: arr,
        n_state: state_regs.len(),
        counters,
    })
}

/// Detect whether a multi-guard `Repeat` loop (like `firmamento`'s iteration + trap) satisfies
/// sound bit-exact Brent cycle detection (state registers dead after loop, additive counters unread).
fn analyze_brent_multi(
    count: u32,
    guards: &[(&Expr, Option<u16>, &[Stmt])],
    after_stmts: &[Stmt],
    out_regs: &[u16],
) -> Option<BrentSpec> {
    if count < 64 || guards.is_empty() {
        return None;
    }
    let mut cand_counters: Vec<(u16, f64)> = Vec::new();
    let mut state_regs: Vec<u16> = Vec::new();
    let mut write_counts = [0u8; 64];

    for (_, _, tb) in guards {
        if tb.len() != 1 {
            return None;
        }
        let Stmt::Assign(assigns) = &tb[0] else {
            return None;
        };
        for (r, expr) in assigns {
            if *r as usize >= 64 {
                return None;
            }
            write_counts[*r as usize] = write_counts[*r as usize].saturating_add(1);
            let delta = match expr {
                Expr::Binary(BinOp::Add, a, b) => match (&**a, &**b) {
                    (Expr::Reg(rr), Expr::Const(c)) if *rr == *r && c.is_finite() => Some(*c),
                    (Expr::Const(c), Expr::Reg(rr)) if *rr == *r && c.is_finite() => Some(*c),
                    _ => None,
                },
                _ => None,
            };
            if let Some(d) = delta {
                if !cand_counters.iter().any(|(cr, _)| *cr == *r) {
                    cand_counters.push((*r, d));
                }
            } else if !state_regs.contains(r) {
                state_regs.push(*r);
            }
        }
    }

    let mut counters: Vec<(u8, f64)> = Vec::new();
    for (cr, d) in cand_counters {
        let multi_written = write_counts[cr as usize] > 1 || state_regs.contains(&cr);
        let read_in_cond = guards.iter().any(|(ce, _, _)| expr_reads_reg(ce, cr));
        let read_in_other = guards.iter().any(|(_, _, tb)| {
            if let Stmt::Assign(assigns) = &tb[0] {
                assigns
                    .iter()
                    .any(|(rr, e)| *rr != cr && expr_reads_reg(e, cr))
            } else {
                true
            }
        });
        if multi_written || read_in_cond || read_in_other {
            if !state_regs.contains(&cr) {
                state_regs.push(cr);
            }
        } else {
            counters.push((cr as u8, d));
        }
    }
    if state_regs.is_empty() || state_regs.len() > 4 || counters.len() > 2 {
        return None;
    }
    for &sr in &state_regs {
        if stmts_read_reg(after_stmts, sr) || out_regs.contains(&sr) {
            return None;
        }
    }
    let mut arr = [0u8; 4];
    for (i, &sr) in state_regs.iter().enumerate() {
        arr[i] = sr as u8;
    }
    Some(BrentSpec {
        state_regs: arr,
        n_state: state_regs.len(),
        counters,
    })
}

fn lower_flat_stmts(
    stmts: &[Stmt],
    out_regs: &[u16],
    consts: &[f64],
    const_base: u8,
    tmp_base: u8,
    max_slot: &mut usize,
    ops: &mut Vec<FlatOp>,
) -> Option<Vec<FlatStmt>> {
    let mut out = Vec::with_capacity(stmts.len());
    for (idx, st) in stmts.iter().enumerate() {
        match st {
            Stmt::Assign(assigns) => {
                let op_start = ops.len();
                let mut nt = tmp_base;
                let mut cse = Vec::new();
                let mut writes = Vec::with_capacity(assigns.len());
                for (r, e) in assigns {
                    if *r as usize >= 64 {
                        return None;
                    }
                    let src =
                        lower_flat_expr(e, consts, const_base, &mut nt, max_slot, &mut cse, ops)?;
                    writes.push((*r as u8, src));
                }
                let op_end = ops.len();
                out.push(FlatStmt::Assign {
                    op_start,
                    op_end,
                    writes,
                });
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_start = ops.len();
                let mut nt = tmp_base;
                let mut cse = Vec::new();
                let cond_reg =
                    lower_flat_expr(cond, consts, const_base, &mut nt, max_slot, &mut cse, ops)?;
                let cond_end = ops.len();
                let tb = lower_flat_stmts(
                    then_body, out_regs, consts, const_base, tmp_base, max_slot, ops,
                )?;
                let eb = lower_flat_stmts(
                    else_body, out_regs, consts, const_base, tmp_base, max_slot, ops,
                )?;
                out.push(FlatStmt::If {
                    cond_start,
                    cond_end,
                    cond_reg,
                    then_body: tb,
                    else_body: eb,
                });
            }
            Stmt::Repeat { count, body } => {
                if *count == 0 {
                    continue;
                }
                let after = &stmts[idx + 1..];
                if let Some(guards) = parse_guarded_repeat_body(body) {
                    if guards.len() == 1 {
                        let (cond_expr, cond_dst, then_body) = guards[0];
                        let cond_start = ops.len();
                        let mut nt = tmp_base;
                        let mut cse = Vec::new();
                        let cond_src_reg = lower_flat_expr(
                            cond_expr, consts, const_base, &mut nt, max_slot, &mut cse, ops,
                        )?;
                        let cond_end = ops.len();
                        let brent = analyze_brent(*count, cond_expr, then_body, after, out_regs);
                        // Fast path: if `then_body` is a single `Assign` and doesn't read `cond_dst`,
                        // keep `cse` alive from `cond_ops` so `r3*r3` and `r4*r4` are computed ONLY ONCE!
                        let body_assign = if then_body.len() == 1 {
                            if let Stmt::Assign(assigns) = &then_body[0] {
                                let reads_cond_dst = cond_dst.map_or(false, |cd| {
                                    assigns.iter().any(|(_, e)| expr_reads_reg(e, cd))
                                });
                                if !reads_cond_dst {
                                    let saved_ops = ops.len();
                                    let mut nt2 = nt;
                                    let mut cse2 = cse;
                                    let mut max2 = *max_slot;
                                    let mut writes = Vec::with_capacity(assigns.len());
                                    let mut ok = true;
                                    for (r, e) in assigns {
                                        if *r as usize >= 64 {
                                            ok = false;
                                            break;
                                        }
                                        if let Some(src) = lower_flat_expr(
                                            e, consts, const_base, &mut nt2, &mut max2, &mut cse2,
                                            ops,
                                        ) {
                                            writes.push((*r as u8, src));
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        *max_slot = max2;
                                        Some((saved_ops, ops.len(), writes))
                                    } else {
                                        ops.truncate(saved_ops);
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let tb = if body_assign.is_some() {
                            Vec::new()
                        } else {
                            lower_flat_stmts(
                                then_body, out_regs, consts, const_base, tmp_base, max_slot, ops,
                            )?
                        };
                        out.push(FlatStmt::RepeatGuarded {
                            count: *count,
                            cond_start,
                            cond_end,
                            cond_src_reg,
                            cond_dst_reg: cond_dst.map(|r| r as u8),
                            body_assign,
                            then_body: tb,
                            brent,
                        });
                    } else {
                        let brent = analyze_brent_multi(*count, &guards, after, out_regs);
                        let mut gspecs = Vec::with_capacity(guards.len());
                        for (cond_expr, cond_dst, then_body) in guards {
                            let cs = ops.len();
                            let mut nt = tmp_base;
                            let mut cse = Vec::new();
                            let cr = lower_flat_expr(
                                cond_expr, consts, const_base, &mut nt, max_slot, &mut cse, ops,
                            )?;
                            let ce = ops.len();
                            let tb = lower_flat_stmts(
                                then_body, out_regs, consts, const_base, tmp_base, max_slot, ops,
                            )?;
                            gspecs.push(GuardSpec {
                                cond_start: cs,
                                cond_end: ce,
                                cond_src_reg: cr,
                                cond_dst_reg: cond_dst.map(|r| r as u8),
                                then_body: tb,
                            });
                        }
                        out.push(FlatStmt::RepeatMultiIf {
                            count: *count,
                            guards: gspecs,
                            brent,
                        });
                    }
                } else {
                    let fb = lower_flat_stmts(
                        body, out_regs, consts, const_base, tmp_base, max_slot, ops,
                    )?;
                    out.push(FlatStmt::RepeatPlain {
                        count: *count,
                        body: fb,
                    });
                }
            }
            Stmt::TableLoop { .. } => return None,
        }
    }
    Some(out)
}

/// Zero-copy, auto-vectorized exact IEEE-754 `f64` kernel over `0..n` active lanes (`n <= FLAT_W`).
#[inline(always)]
fn eval_flat_ops_n(ops: &[FlatOp], regs: &mut [[f64; FLAT_W]], n: usize) {
    const DEG2RAD: f64 = std::f64::consts::PI / 180.0;
    const RAD2DEG: f64 = 180.0 / std::f64::consts::PI;
    let base = regs.as_mut_ptr();
    for &op in ops {
        unsafe {
            match op {
                FlatOp::Add { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = *pa.add(l) + *pb.add(l);
                    }
                }
                FlatOp::Sub { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = *pa.add(l) - *pb.add(l);
                    }
                }
                FlatOp::Mul { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = *pa.add(l) * *pb.add(l);
                    }
                }
                FlatOp::Sq { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        let x = *pa.add(l);
                        *pd.add(l) = x * x;
                    }
                }
                FlatOp::Div { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        let bv = *pb.add(l);
                        *pd.add(l) = if bv != 0.0 { *pa.add(l) / bv } else { 0.0 };
                    }
                }
                FlatOp::Exp { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).powf(*pb.add(l));
                    }
                }
                FlatOp::AtanDeg { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        let mut ang = (*pa.add(l)).atan2(*pb.add(l)) * RAD2DEG;
                        if ang < 0.0 {
                            ang += 360.0;
                        }
                        *pd.add(l) = ang;
                    }
                }
                FlatOp::Abs { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).abs();
                    }
                }
                FlatOp::Neg { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = -*pa.add(l);
                    }
                }
                FlatOp::Sqrt { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).max(0.0).sqrt();
                    }
                }
                FlatOp::SinDeg { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l) * DEG2RAD).sin();
                    }
                }
                FlatOp::CosDeg { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l) * DEG2RAD).cos();
                    }
                }
                FlatOp::Ln { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).ln();
                    }
                }
                FlatOp::Log10 { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).log10();
                    }
                }
                FlatOp::Floor { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).floor();
                    }
                }
                FlatOp::Ceil { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).ceil();
                    }
                }
                FlatOp::Round { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l) + 0.5).floor();
                    }
                }
                FlatOp::Trunc { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (*pa.add(l)).trunc();
                    }
                }
                FlatOp::Lt { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = if *pa.add(l) < *pb.add(l) { 1.0 } else { 0.0 };
                    }
                }
                FlatOp::Le { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = if *pa.add(l) <= *pb.add(l) { 1.0 } else { 0.0 };
                    }
                }
                FlatOp::Eq { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = if *pa.add(l) == *pb.add(l) { 1.0 } else { 0.0 };
                    }
                }
                FlatOp::Ne { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = if *pa.add(l) != *pb.add(l) { 1.0 } else { 0.0 };
                    }
                }
                FlatOp::And { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = ((*pa.add(l) as i64) & (*pb.add(l) as i64)) as f64;
                    }
                }
                FlatOp::Or { dst, a, b } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pb = (*base.add(b as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = ((*pa.add(l) as i64) | (*pb.add(l) as i64)) as f64;
                    }
                }
                FlatOp::Not { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = if *pa.add(l) == 0.0 { 1.0 } else { 0.0 };
                    }
                }
                FlatOp::BitNot { dst, a } => {
                    let pa = (*base.add(a as usize)).as_ptr();
                    let pd = (*base.add(dst as usize)).as_mut_ptr();
                    for l in 0..n {
                        *pd.add(l) = (!((*pa.add(l)).trunc() as i64)) as f64;
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn commit_writes_masked(writes: &[(u8, u8)], regs: &mut [[f64; FLAT_W]], mask: u64) {
    if writes.len() <= 1 {
        if let Some(&(dst, src)) = writes.first() {
            if dst != src {
                if mask == u64::MAX {
                    regs[dst as usize] = regs[src as usize];
                } else {
                    let vs = regs[src as usize];
                    let vd = &mut regs[dst as usize];
                    let mut m = mask;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        vd[l] = vs[l];
                        m &= m - 1;
                    }
                }
            }
        }
        return;
    }
    // Stage all source register vectors before writing any destination register so simultaneous
    // parallel swaps (e.g. `[(0, 1), (1, 0)]` from `{ exch } if`) never clobber an input slot!
    let mut staged = [[0.0f64; FLAT_W]; 64];
    let n_w = writes.len().min(64);
    for i in 0..n_w {
        staged[i] = regs[writes[i].1 as usize];
    }
    if mask == u64::MAX {
        for i in 0..n_w {
            let (dst, src) = writes[i];
            if dst != src {
                regs[dst as usize] = staged[i];
            }
        }
    } else {
        for i in 0..n_w {
            let (dst, src) = writes[i];
            if dst != src {
                let vs = staged[i];
                let vd = &mut regs[dst as usize];
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    vd[l] = vs[l];
                    m &= m - 1;
                }
            }
        }
    }
}

/// Commit writes for `mask` AND return bitmask of lanes whose live register bit-pattern changed!
#[inline(always)]
fn commit_writes_changed(writes: &[(u8, u8)], regs: &mut [[f64; FLAT_W]], mask: u64) -> u64 {
    let mut changed = 0u64;
    if writes.len() <= 1 {
        if let Some(&(dst, src)) = writes.first() {
            if dst != src {
                let vs = regs[src as usize];
                let vd = &mut regs[dst as usize];
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    let nv = vs[l];
                    if vd[l].to_bits() != nv.to_bits() {
                        vd[l] = nv;
                        changed |= 1u64 << l;
                    }
                    m &= m - 1;
                }
            }
        }
        return changed;
    }
    let mut staged = [[0.0f64; FLAT_W]; 64];
    let n_w = writes.len().min(64);
    for i in 0..n_w {
        staged[i] = regs[writes[i].1 as usize];
    }
    for i in 0..n_w {
        let (dst, src) = writes[i];
        if dst != src {
            let vs = staged[i];
            let vd = &mut regs[dst as usize];
            let mut m = mask;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                let nv = vs[l];
                if vd[l].to_bits() != nv.to_bits() {
                    vd[l] = nv;
                    changed |= 1u64 << l;
                }
                m &= m - 1;
            }
        }
    }
    changed
}

fn exec_flat_stmts_changed(
    stmts: &[FlatStmt],
    ops: &[FlatOp],
    regs: &mut [[f64; FLAT_W]],
    n_active: usize,
    mask: u64,
) -> u64 {
    if mask == 0 {
        return 0;
    }
    let mut changed = 0u64;
    for st in stmts {
        match st {
            FlatStmt::Assign {
                op_start,
                op_end,
                writes,
            } => {
                eval_flat_ops_n(&ops[*op_start..*op_end], regs, n_active);
                changed |= commit_writes_changed(writes, regs, mask);
            }
            FlatStmt::If {
                cond_start,
                cond_end,
                cond_reg,
                then_body,
                else_body,
            } => {
                eval_flat_ops_n(&ops[*cond_start..*cond_end], regs, n_active);
                let vc = regs[*cond_reg as usize];
                let mut then_mask = 0u64;
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    if vc[l] != 0.0 {
                        then_mask |= 1u64 << l;
                    }
                    m &= m - 1;
                }
                let else_mask = mask & !then_mask;
                if then_mask != 0 && !then_body.is_empty() {
                    changed |= exec_flat_stmts_changed(then_body, ops, regs, n_active, then_mask);
                }
                if else_mask != 0 && !else_body.is_empty() {
                    changed |= exec_flat_stmts_changed(else_body, ops, regs, n_active, else_mask);
                }
            }
            _ => {
                // Nested repeat inside multi-if: conservatively treat all masked lanes as changed
                changed |= mask;
            }
        }
    }
    changed
}

fn exec_flat_stmts_64(
    stmts: &[FlatStmt],
    ops: &[FlatOp],
    regs: &mut [[f64; FLAT_W]],
    scratch: &mut [[f64; FLAT_W]],
    num_live: usize,
    mask: u64,
) {
    if mask == 0 {
        return;
    }
    for st in stmts {
        match st {
            FlatStmt::Assign {
                op_start,
                op_end,
                writes,
            } => {
                eval_flat_ops_n(&ops[*op_start..*op_end], regs, FLAT_W);
                commit_writes_masked(writes, regs, mask);
            }
            FlatStmt::If {
                cond_start,
                cond_end,
                cond_reg,
                then_body,
                else_body,
            } => {
                eval_flat_ops_n(&ops[*cond_start..*cond_end], regs, FLAT_W);
                let vc = regs[*cond_reg as usize];
                let mut then_mask = 0u64;
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    if vc[l] != 0.0 {
                        then_mask |= 1u64 << l;
                    }
                    m &= m - 1;
                }
                let else_mask = mask & !then_mask;
                if then_mask != 0 && !then_body.is_empty() {
                    exec_flat_stmts_64(then_body, ops, regs, scratch, num_live, then_mask);
                }
                if else_mask != 0 && !else_body.is_empty() {
                    exec_flat_stmts_64(else_body, ops, regs, scratch, num_live, else_mask);
                }
            }
            FlatStmt::RepeatGuarded {
                count,
                cond_start,
                cond_end,
                cond_src_reg,
                cond_dst_reg,
                body_assign,
                then_body,
                brent,
            } => {
                // Stream-compact active lanes `0..alive` into L1-resident `scratch`!
                let mut orig_idx = [0u8; FLAT_W];
                let mut alive = 0usize;
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    orig_idx[alive] = l as u8;
                    for r in 0..num_live {
                        scratch[r][alive] = regs[r][l];
                    }
                    alive += 1;
                    m &= m - 1;
                }
                if alive == 0 {
                    continue;
                }
                let cond_ops = &ops[*cond_start..*cond_end];
                let mut snap = [[0u64; FLAT_W]; 4];
                let mut power = 16u32;
                let mut next_snap = 15u32;

                for iter in 0..*count {
                    eval_flat_ops_n(cond_ops, scratch, alive);
                    let vc = scratch[*cond_src_reg as usize];
                    let mut all_pass = true;
                    for l in 0..alive {
                        if vc[l] == 0.0 {
                            all_pass = false;
                            break;
                        }
                    }
                    if !all_pass {
                        let mut dst = 0usize;
                        for l in 0..alive {
                            if vc[l] == 0.0 {
                                let oi = orig_idx[l] as usize;
                                for r in 0..num_live {
                                    regs[r][oi] = scratch[r][l];
                                }
                                if let Some(cd) = *cond_dst_reg {
                                    regs[cd as usize][oi] = 0.0;
                                }
                            } else {
                                if dst != l {
                                    orig_idx[dst] = orig_idx[l];
                                    for r in 0..num_live {
                                        scratch[r][dst] = scratch[r][l];
                                    }
                                    // Also compact any CSE temps generated by `cond_ops`!
                                    if body_assign.is_some() {
                                        for op in cond_ops {
                                            let td = flat_op_dst(*op) as usize;
                                            scratch[td][dst] = scratch[td][l];
                                        }
                                    }
                                    if brent.is_some() && iter > 15 {
                                        for si in 0..4 {
                                            snap[si][dst] = snap[si][l];
                                        }
                                    }
                                }
                                dst += 1;
                            }
                        }
                        alive = dst;
                        if alive == 0 {
                            break;
                        }
                    }
                    if let Some(cd) = *cond_dst_reg {
                        let cd_u = cd as usize;
                        for l in 0..alive {
                            scratch[cd_u][l] = 1.0;
                        }
                    }
                    if let Some((bs, be, ref writes)) = body_assign {
                        eval_flat_ops_n(&ops[*bs..*be], scratch, alive);
                        for &(dst_r, src_r) in writes {
                            if dst_r != src_r {
                                let pd = scratch[dst_r as usize].as_mut_ptr();
                                let ps = scratch[src_r as usize].as_ptr();
                                unsafe {
                                    std::ptr::copy_nonoverlapping(ps, pd, alive);
                                }
                            }
                        }
                    } else {
                        let amask = if alive == 64 {
                            u64::MAX
                        } else {
                            (1u64 << alive) - 1
                        };
                        let _ = exec_flat_stmts_changed(then_body, ops, scratch, alive, amask);
                    }

                    if let Some(ref b) = brent {
                        if iter > 15 {
                            let mut any_hit = false;
                            for l in 0..alive {
                                let mut same = true;
                                for si in 0..b.n_state {
                                    if scratch[b.state_regs[si] as usize][l].to_bits()
                                        != snap[si][l]
                                    {
                                        same = false;
                                        break;
                                    }
                                }
                                if same {
                                    any_hit = true;
                                    break;
                                }
                            }
                            if any_hit {
                                let rem = (*count - 1 - iter) as f64;
                                let mut dst = 0usize;
                                for l in 0..alive {
                                    let mut same = true;
                                    for si in 0..b.n_state {
                                        if scratch[b.state_regs[si] as usize][l].to_bits()
                                            != snap[si][l]
                                        {
                                            same = false;
                                            break;
                                        }
                                    }
                                    if same {
                                        let oi = orig_idx[l] as usize;
                                        for r in 0..num_live {
                                            regs[r][oi] = scratch[r][l];
                                        }
                                        for &(cr, delta) in &b.counters {
                                            regs[cr as usize][oi] += rem * delta;
                                        }
                                    } else {
                                        if dst != l {
                                            orig_idx[dst] = orig_idx[l];
                                            for r in 0..num_live {
                                                scratch[r][dst] = scratch[r][l];
                                            }
                                            for si in 0..b.n_state {
                                                snap[si][dst] = snap[si][l];
                                            }
                                        }
                                        dst += 1;
                                    }
                                }
                                alive = dst;
                                if alive == 0 {
                                    break;
                                }
                            }
                        }
                        if iter == next_snap {
                            for si in 0..b.n_state {
                                let vr = &scratch[b.state_regs[si] as usize];
                                for l in 0..alive {
                                    snap[si][l] = vr[l].to_bits();
                                }
                            }
                            power = power.saturating_mul(2);
                            next_snap = iter.saturating_add(power);
                        }
                    }
                }
                // Scatter any lanes that survived all `count` iterations back to `regs`
                for l in 0..alive {
                    let oi = orig_idx[l] as usize;
                    for r in 0..num_live {
                        regs[r][oi] = scratch[r][l];
                    }
                }
            }
            FlatStmt::RepeatMultiIf {
                count,
                guards,
                brent,
            } => {
                // Stream-compacted multi-guard loop with exact bit-identical fixed-point & Brent cycle eviction!
                let mut orig_idx = [0u8; FLAT_W];
                let mut alive = 0usize;
                let mut m = mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    orig_idx[alive] = l as u8;
                    for r in 0..num_live {
                        scratch[r][alive] = regs[r][l];
                    }
                    alive += 1;
                    m &= m - 1;
                }
                if alive == 0 {
                    continue;
                }
                let mut snap = [[0u64; FLAT_W]; 4];
                let mut snap_cnt = [[0.0f64; FLAT_W]; 2];
                let mut last_snap_iter = 0u32;
                let mut power = 16u32;
                let mut next_snap = 15u32;

                for iter in 0..*count {
                    let amask = if alive == 64 {
                        u64::MAX
                    } else {
                        (1u64 << alive) - 1
                    };
                    let mut iter_changed = 0u64;
                    for g in guards {
                        eval_flat_ops_n(&ops[g.cond_start..g.cond_end], scratch, alive);
                        let vc = scratch[g.cond_src_reg as usize];
                        if let Some(cd) = g.cond_dst_reg {
                            let cd_u = cd as usize;
                            for l in 0..alive {
                                scratch[cd_u][l] = vc[l];
                            }
                        }
                        let mut sub_mask = 0u64;
                        for l in 0..alive {
                            if vc[l] != 0.0 {
                                sub_mask |= 1u64 << l;
                            }
                        }
                        if sub_mask != 0 {
                            iter_changed |= exec_flat_stmts_changed(
                                &g.then_body,
                                ops,
                                scratch,
                                alive,
                                sub_mask,
                            );
                        }
                    }
                    if iter_changed != amask {
                        let mut dst = 0usize;
                        for l in 0..alive {
                            if (iter_changed & (1u64 << l)) == 0 {
                                let oi = orig_idx[l] as usize;
                                for r in 0..num_live {
                                    regs[r][oi] = scratch[r][l];
                                }
                            } else {
                                if dst != l {
                                    orig_idx[dst] = orig_idx[l];
                                    for r in 0..num_live {
                                        scratch[r][dst] = scratch[r][l];
                                    }
                                    if brent.is_some() && iter > 15 {
                                        for si in 0..4 {
                                            snap[si][dst] = snap[si][l];
                                        }
                                        for ci in 0..2 {
                                            snap_cnt[ci][dst] = snap_cnt[ci][l];
                                        }
                                    }
                                }
                                dst += 1;
                            }
                        }
                        alive = dst;
                        if alive == 0 {
                            break;
                        }
                    }

                    if let Some(ref b) = brent {
                        if iter > 15 {
                            let period = (iter - last_snap_iter) as f64;
                            let mut any_hit = false;
                            for l in 0..alive {
                                let mut same = true;
                                for si in 0..b.n_state {
                                    if scratch[b.state_regs[si] as usize][l].to_bits()
                                        != snap[si][l]
                                    {
                                        same = false;
                                        break;
                                    }
                                }
                                if same {
                                    any_hit = true;
                                    break;
                                }
                            }
                            if any_hit {
                                let rem = (*count - 1 - iter) as f64;
                                let mut dst = 0usize;
                                for l in 0..alive {
                                    let mut same = true;
                                    for si in 0..b.n_state {
                                        if scratch[b.state_regs[si] as usize][l].to_bits()
                                            != snap[si][l]
                                        {
                                            same = false;
                                            break;
                                        }
                                    }
                                    if same {
                                        // Verify every counter either incremented every step of the cycle or stayed fixed
                                        let mut uniform = true;
                                        for (ci, &(cr, delta)) in b.counters.iter().enumerate() {
                                            let dc = scratch[cr as usize][l] - snap_cnt[ci][l];
                                            if dc != 0.0 && dc != period * delta {
                                                uniform = false;
                                                break;
                                            }
                                        }
                                        if uniform {
                                            let oi = orig_idx[l] as usize;
                                            for r in 0..num_live {
                                                regs[r][oi] = scratch[r][l];
                                            }
                                            for (ci, &(cr, delta)) in b.counters.iter().enumerate() {
                                                let dc = scratch[cr as usize][l] - snap_cnt[ci][l];
                                                if dc != 0.0 {
                                                    regs[cr as usize][oi] += rem * delta;
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                    if dst != l {
                                        orig_idx[dst] = orig_idx[l];
                                        for r in 0..num_live {
                                            scratch[r][dst] = scratch[r][l];
                                        }
                                        for si in 0..b.n_state {
                                            snap[si][dst] = snap[si][l];
                                        }
                                        for ci in 0..b.counters.len() {
                                            snap_cnt[ci][dst] = snap_cnt[ci][l];
                                        }
                                    }
                                    dst += 1;
                                }
                                alive = dst;
                                if alive == 0 {
                                    break;
                                }
                            }
                        }
                        if iter == next_snap {
                            last_snap_iter = iter;
                            for si in 0..b.n_state {
                                let vr = &scratch[b.state_regs[si] as usize];
                                for l in 0..alive {
                                    snap[si][l] = vr[l].to_bits();
                                }
                            }
                            for (ci, &(cr, _)) in b.counters.iter().enumerate() {
                                let vc = &scratch[cr as usize];
                                for l in 0..alive {
                                    snap_cnt[ci][l] = vc[l];
                                }
                            }
                            power = power.saturating_mul(2);
                            next_snap = iter.saturating_add(power);
                        }
                    }
                }
                for l in 0..alive {
                    let oi = orig_idx[l] as usize;
                    for r in 0..num_live {
                        regs[r][oi] = scratch[r][l];
                    }
                }
            }
            FlatStmt::RepeatPlain { count, body } => {
                for _ in 0..*count {
                    exec_flat_stmts_64(body, ops, regs, scratch, num_live, mask);
                }
            }
        }
    }
}

#[inline(always)]
fn flat_op_dst(op: FlatOp) -> u8 {
    match op {
        FlatOp::Add { dst, .. }
        | FlatOp::Sub { dst, .. }
        | FlatOp::Mul { dst, .. }
        | FlatOp::Sq { dst, .. }
        | FlatOp::Div { dst, .. }
        | FlatOp::Exp { dst, .. }
        | FlatOp::AtanDeg { dst, .. }
        | FlatOp::Abs { dst, .. }
        | FlatOp::Neg { dst, .. }
        | FlatOp::Sqrt { dst, .. }
        | FlatOp::SinDeg { dst, .. }
        | FlatOp::CosDeg { dst, .. }
        | FlatOp::Ln { dst, .. }
        | FlatOp::Log10 { dst, .. }
        | FlatOp::Floor { dst, .. }
        | FlatOp::Ceil { dst, .. }
        | FlatOp::Round { dst, .. }
        | FlatOp::Trunc { dst, .. }
        | FlatOp::Lt { dst, .. }
        | FlatOp::Le { dst, .. }
        | FlatOp::Eq { dst, .. }
        | FlatOp::Ne { dst, .. }
        | FlatOp::And { dst, .. }
        | FlatOp::Or { dst, .. }
        | FlatOp::Not { dst, .. }
        | FlatOp::BitNot { dst, .. } => dst,
    }
}

fn stmt_cost(st: &Stmt) -> u64 {
    match st {
        Stmt::Assign(a) => a.len() as u64 * 4,
        Stmt::If {
            then_body,
            else_body,
            ..
        } => {
            2 + then_body.iter().map(stmt_cost).sum::<u64>()
                + else_body.iter().map(stmt_cost).sum::<u64>()
        }
        Stmt::Repeat { count, body } => {
            (*count as u64) * body.iter().map(stmt_cost).sum::<u64>().max(1)
        }
        Stmt::TableLoop { rows, .. } => (rows.len() as u64) * 6,
    }
}

fn emit_msl_stmt(
    st: &Stmt,
    out: &mut String,
    table: &mut Vec<[i32; 4]>,
    loop_id: &mut usize,
    indent: &str,
) -> Option<()> {
    if out.len() > 64_000 {
        return None;
    }
    match st {
        Stmt::Assign(assigns) => {
            // Simultaneous assignment via block-scoped temporaries so `r0 = r1; r1 = r0 + ...` swaps cleanly!
            let _ = writeln!(out, "{indent}{{");
            for (k, (_, e)) in assigns.iter().enumerate() {
                let expr_s = emit_msl_expr(e, false)?;
                let _ = writeln!(out, "{indent}  float _t{k} = {expr_s};");
            }
            for (k, (r, _)) in assigns.iter().enumerate() {
                let _ = writeln!(out, "{indent}  r{r} = _t{k};");
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let cs = emit_msl_expr(cond, false)?;
            let _ = writeln!(out, "{indent}if (({cs}) != 0.0f) {{");
            let next_ind = format!("{indent}  ");
            for s in then_body {
                emit_msl_stmt(s, out, table, loop_id, &next_ind)?;
            }
            if !else_body.is_empty() {
                let _ = writeln!(out, "{indent}}} else {{");
                for s in else_body {
                    emit_msl_stmt(s, out, table, loop_id, &next_ind)?;
                }
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::Repeat { count, body } => {
            let lid = *loop_id;
            *loop_id += 1;
            let all_ifs = !body.is_empty()
                && body.iter().all(|s| {
                    matches!(
                        s,
                        Stmt::If {
                            else_body,
                            ..
                        } if else_body.is_empty()
                    )
                });
            let _ = writeln!(
                out,
                "{indent}for (uint _i{lid} = 0; _i{lid} < {count}u; ++_i{lid}) {{"
            );
            let next_ind = format!("{indent}  ");
            if all_ifs && body.len() == 1 {
                // Mathematical fixed-point: `if (c) { body }` with no else -> if !c, state never changes again!
                if let Stmt::If { cond, then_body, .. } = &body[0] {
                    let cs = emit_msl_expr(cond, false)?;
                    let _ = writeln!(out, "{next_ind}if (({cs}) == 0.0f) break;");
                    for s in then_body {
                        emit_msl_stmt(s, out, table, loop_id, &next_ind)?;
                    }
                }
            } else if all_ifs {
                // Multiple guarded statements with no else: if NONE fire in an iteration, state is fixed forever!
                let _ = writeln!(out, "{next_ind}bool _chg{lid} = false;");
                for s in body {
                    if let Stmt::If { cond, then_body, .. } = s {
                        let cs = emit_msl_expr(cond, false)?;
                        let _ = writeln!(out, "{next_ind}if (({cs}) != 0.0f) {{");
                        let sub_ind = format!("{next_ind}  ");
                        let _ = writeln!(out, "{sub_ind}_chg{lid} = true;");
                        for ts in then_body {
                            emit_msl_stmt(ts, out, table, loop_id, &sub_ind)?;
                        }
                        let _ = writeln!(out, "{next_ind}}}");
                    }
                }
                let _ = writeln!(out, "{next_ind}if (!_chg{lid}) break;");
            } else {
                for s in body {
                    emit_msl_stmt(s, out, table, loop_id, &next_ind)?;
                }
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::TableLoop {
            skeletons,
            rows,
            integer_mode,
        } => {
            let base = table.len();
            let count = rows.len();
            table.extend_from_slice(rows);
            let lid = *loop_id;
            *loop_id += 1;

            if *integer_mode {
                // Collect live registers touched by these skeletons and lift them into exact `uint` locals!
                // Using unsigned `uint` lets Apple GPU lower `% CONST_P` to a single 2-cycle `mulhi`!
                let mut touched: Vec<u16> = Vec::new();
                for sk in skeletons {
                    for (r, e) in sk {
                        if !touched.contains(r) {
                            touched.push(*r);
                        }
                        collect_regs(e, &mut touched);
                    }
                }
                touched.sort_unstable();
                for &r in &touched {
                    let _ = writeln!(out, "{indent}uint ir{r} = uint(max(r{r}, 0.0f));");
                }
                let _ = writeln!(
                    out,
                    "{indent}for (uint _i{lid} = {base}u; _i{lid} < {}u; ++_i{lid}) {{",
                    base + count
                );
                let _ = writeln!(out, "{indent}  uint4 _row = as_type<uint4>(TBL[_i{lid}]);");
                let _ = writeln!(out, "{indent}  switch (_row.x) {{");
                for (sid, sk) in skeletons.iter().enumerate() {
                    let _ = writeln!(out, "{indent}    case {sid}u: {{");
                    for (k, (_, e)) in sk.iter().enumerate() {
                        let es = emit_msl_expr(e, true)?;
                        let _ = writeln!(out, "{indent}      uint _it{k} = {es};");
                    }
                    for (k, (r, _)) in sk.iter().enumerate() {
                        let _ = writeln!(out, "{indent}      ir{r} = _it{k};");
                    }
                    let _ = writeln!(out, "{indent}      break;\n{indent}    }}");
                }
                let _ = writeln!(out, "{indent}  }}\n{indent}}}");
                for &r in &touched {
                    let _ = writeln!(out, "{indent}r{r} = float(ir{r});");
                }
            } else {
                let _ = writeln!(
                    out,
                    "{indent}for (uint _i{lid} = {base}u; _i{lid} < {}u; ++_i{lid}) {{",
                    base + count
                );
                let _ = writeln!(out, "{indent}  int4 _row = TBL[_i{lid}];");
                let _ = writeln!(out, "{indent}  switch (_row.x) {{");
                for (sid, sk) in skeletons.iter().enumerate() {
                    let _ = writeln!(out, "{indent}    case {sid}: {{");
                    for (k, (_, e)) in sk.iter().enumerate() {
                        let es = emit_msl_expr(e, false)?;
                        let _ = writeln!(out, "{indent}      float _ft{k} = {es};");
                    }
                    for (k, (r, _)) in sk.iter().enumerate() {
                        let _ = writeln!(out, "{indent}      r{r} = _ft{k};");
                    }
                    let _ = writeln!(out, "{indent}      break;\n{indent}    }}");
                }
                let _ = writeln!(out, "{indent}  }}\n{indent}}}");
            }
            Some(())
        }
    }
}

fn collect_regs(e: &Expr, out: &mut Vec<u16>) {
    match e {
        Expr::Reg(r) if *r < PARAM_BASE => {
            if !out.contains(r) {
                out.push(*r);
            }
        }
        Expr::Unary(_, a) => collect_regs(a, out),
        Expr::Binary(_, a, b) => {
            collect_regs(a, out);
            collect_regs(b, out);
        }
        _ => {}
    }
}

fn emit_msl_df_stmt(st: &Stmt, out: &mut String, loop_id: &mut usize, indent: &str) -> Option<()> {
    if out.len() > 64_000 {
        return None;
    }
    match st {
        Stmt::Assign(assigns) => {
            let _ = writeln!(out, "{indent}{{");
            for (k, (_, e)) in assigns.iter().enumerate() {
                let expr_s = emit_msl_df_expr(e)?;
                let _ = writeln!(out, "{indent}  float2 _t{k} = {expr_s};");
            }
            for (k, (r, _)) in assigns.iter().enumerate() {
                let _ = writeln!(out, "{indent}  r{r} = _t{k};");
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let cs = emit_msl_df_cond(cond)?;
            let _ = writeln!(out, "{indent}if ({cs}) {{");
            let next_ind = format!("{indent}  ");
            for s in then_body {
                emit_msl_df_stmt(s, out, loop_id, &next_ind)?;
            }
            if !else_body.is_empty() {
                let _ = writeln!(out, "{indent}}} else {{");
                for s in else_body {
                    emit_msl_df_stmt(s, out, loop_id, &next_ind)?;
                }
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::Repeat { count, body } => {
            let lid = *loop_id;
            *loop_id += 1;
            let all_ifs = !body.is_empty()
                && body.iter().all(|s| {
                    matches!(s, Stmt::If { else_body, .. } if else_body.is_empty())
                });
            let _ = writeln!(out, "{indent}for (uint _i{lid} = 0; _i{lid} < {count}u; ++_i{lid}) {{");
            let next_ind = format!("{indent}  ");
            if all_ifs && body.len() == 1 {
                if let Stmt::If { cond, then_body, .. } = &body[0] {
                    let cs = emit_msl_df_cond(cond)?;
                    let _ = writeln!(out, "{next_ind}if (!({cs})) break;");
                    for s in then_body {
                        emit_msl_df_stmt(s, out, loop_id, &next_ind)?;
                    }
                }
            } else if all_ifs {
                let _ = writeln!(out, "{next_ind}bool _chg{lid} = false;");
                for s in body {
                    if let Stmt::If { cond, then_body, .. } = s {
                        let cs = emit_msl_df_cond(cond)?;
                        let _ = writeln!(out, "{next_ind}if ({cs}) {{");
                        let sub_ind = format!("{next_ind}  ");
                        let _ = writeln!(out, "{sub_ind}_chg{lid} = true;");
                        for ts in then_body {
                            emit_msl_df_stmt(ts, out, loop_id, &sub_ind)?;
                        }
                        let _ = writeln!(out, "{next_ind}}}");
                    }
                }
                let _ = writeln!(out, "{next_ind}if (!_chg{lid}) break;");
            } else {
                for s in body {
                    emit_msl_df_stmt(s, out, loop_id, &next_ind)?;
                }
            }
            let _ = writeln!(out, "{indent}}}");
            Some(())
        }
        Stmt::TableLoop { .. } => None,
    }
}

fn emit_msl_df_cond(e: &Expr) -> Option<String> {
    match e {
        Expr::Binary(BinOp::Lt, a, b) => Some(format!("(df_cmp_val({}, {}) < 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::Le, a, b) => Some(format!("(df_cmp_val({}, {}) <= 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::Gt, a, b) => Some(format!("(df_cmp_val({}, {}) > 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::Ge, a, b) => Some(format!("(df_cmp_val({}, {}) >= 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::Eq, a, b) => Some(format!("(df_cmp_val({}, {}) == 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::Ne, a, b) => Some(format!("(df_cmp_val({}, {}) != 0.0f)", emit_msl_df_expr(a)?, emit_msl_df_expr(b)?)),
        Expr::Binary(BinOp::And, a, b) => Some(format!("(({}) && ({}))", emit_msl_df_cond(a)?, emit_msl_df_cond(b)?)),
        Expr::Binary(BinOp::Or, a, b) => Some(format!("(({}) || ({}))", emit_msl_df_cond(a)?, emit_msl_df_cond(b)?)),
        Expr::Unary(UnOp::Not, a) => Some(format!("(!({}))", emit_msl_df_cond(a)?)),
        _ => Some(format!("(({}).x != 0.0f)", emit_msl_df_expr(e)?)),
    }
}

fn emit_msl_df_expr(e: &Expr) -> Option<String> {
    match e {
        Expr::Const(c) => {
            let hi = *c as f32;
            let lo = (*c - hi as f64) as f32;
            Some(format!("df_make({hi:.9e}f, {lo:.9e}f)"))
        }
        Expr::Reg(r) if *r < PARAM_BASE => Some(format!("r{r}")),
        Expr::Reg(_) => None,
        Expr::Unary(op, a) => {
            let sa = emit_msl_df_expr(a)?;
            Some(match op {
                UnOp::Abs => format!("df_abs({sa})"),
                UnOp::Neg => format!("df_neg({sa})"),
                UnOp::Sqrt => format!("df_sqrt({sa})"),
                UnOp::Sin => format!("df_sin({sa})"),
                UnOp::Cos => format!("df_cos({sa})"),
                UnOp::Ln => format!("df_from(log(({sa}).x))"),
                UnOp::Log => format!("df_from(log10(({sa}).x))"),
                UnOp::Floor => format!("df_from(floor(({sa}).x))"),
                UnOp::Ceil => format!("df_from(ceil(({sa}).x))"),
                UnOp::Round => format!("df_from(floor(({sa}).x + 0.5f))"),
                UnOp::Trunc => format!("df_from(trunc(({sa}).x))"),
                UnOp::Not => format!("df_from(({sa}).x == 0.0f ? 1.0f : 0.0f)"),
                UnOp::BitNot => format!("df_from(float(~int(({sa}).x)))"),
            })
        }
        Expr::Binary(op, a, b) => {
            let sa = emit_msl_df_expr(a)?;
            let sb = emit_msl_df_expr(b)?;
            Some(match op {
                BinOp::Add => format!("df_add({sa}, {sb})"),
                BinOp::Sub => format!("df_sub({sa}, {sb})"),
                BinOp::Mul => format!("df_mul({sa}, {sb})"),
                BinOp::Div => format!("df_div({sa}, {sb})"),
                BinOp::Exp => format!("df_from(pow(({sa}).x, ({sb}).x))"),
                BinOp::Atan => format!("df_from((atan2(({sa}).x, ({sb}).x) * 57.2957795f < 0.0f ? atan2(({sa}).x, ({sb}).x) * 57.2957795f + 360.0f : atan2(({sa}).x, ({sb}).x) * 57.2957795f))"),
                BinOp::Eq => format!("df_from(df_cmp_val({sa}, {sb}) == 0.0f ? 1.0f : 0.0f)"),
                BinOp::Ne => format!("df_from(df_cmp_val({sa}, {sb}) != 0.0f ? 1.0f : 0.0f)"),
                BinOp::Lt => format!("df_from(df_cmp_val({sa}, {sb}) < 0.0f ? 1.0f : 0.0f)"),
                BinOp::Le => format!("df_from(df_cmp_val({sa}, {sb}) <= 0.0f ? 1.0f : 0.0f)"),
                BinOp::Gt => format!("df_from(df_cmp_val({sa}, {sb}) > 0.0f ? 1.0f : 0.0f)"),
                BinOp::Ge => format!("df_from(df_cmp_val({sa}, {sb}) >= 0.0f ? 1.0f : 0.0f)"),
                BinOp::And => format!("df_from(float(int(({sa}).x) & int(({sb}).x)))"),
                BinOp::Or => format!("df_from(float(int(({sa}).x) | int(({sb}).x)))"),
                _ => return None,
            })
        }
    }
}

fn emit_msl_expr(e: &Expr, int_mode: bool) -> Option<String> {
    match e {
        Expr::Const(c) => {
            if int_mode {
                Some(format!("({}u)", (*c).max(0.0) as u32))
            } else {
                Some(format!("({:.9e}f)", *c as f32))
            }
        }
        Expr::Reg(r) if *r >= PARAM_BASE => {
            let field = match *r - PARAM_BASE {
                0 => "y",
                1 => "z",
                2 => "w",
                _ => return None,
            };
            if int_mode {
                Some(format!("_row.{field}"))
            } else {
                Some(format!("float(_row.{field})"))
            }
        }
        Expr::Reg(r) => {
            if int_mode {
                Some(format!("ir{r}"))
            } else {
                Some(format!("r{r}"))
            }
        }
        Expr::Unary(op, a) => {
            let sa = emit_msl_expr(a, int_mode)?;
            if int_mode {
                return Some(match op {
                    UnOp::Abs | UnOp::Trunc | UnOp::Floor | UnOp::Ceil => sa,
                    UnOp::Neg => format!("(-{sa})"),
                    _ => return None,
                });
            }
            Some(match op {
                UnOp::Abs => format!("fabs({sa})"),
                UnOp::Neg => format!("(-{sa})"),
                UnOp::Sqrt => format!("sqrt(max({sa}, 0.0f))"),
                UnOp::Sin => format!("ps_sin({sa})"),
                UnOp::Cos => format!("ps_cos({sa})"),
                UnOp::Ln => format!("log({sa})"),
                UnOp::Log => format!("log10({sa})"),
                UnOp::Floor => format!("floor({sa})"),
                UnOp::Ceil => format!("ceil({sa})"),
                UnOp::Round => format!("floor(({sa}) + 0.5f)"),
                UnOp::Trunc => format!("trunc({sa})"),
                UnOp::Not => format!("(({sa}) == 0.0f ? 1.0f : 0.0f)"),
                UnOp::BitNot => format!("float(~int({sa}))"),
            })
        }
        Expr::Binary(op, a, b) => {
            let sa = emit_msl_expr(a, int_mode)?;
            let sb = emit_msl_expr(b, int_mode)?;
            if int_mode {
                let const_pos_b = matches!(b.as_ref(), Expr::Const(c) if *c >= 1.0 && c.fract() == 0.0);
                return Some(match op {
                    BinOp::Add => format!("({sa} + {sb})"),
                    BinOp::Sub => format!("({sa} - {sb})"),
                    BinOp::Mul => format!("({sa} * {sb})"),
                    BinOp::Mod => {
                        if const_pos_b {
                            format!("({sa} % {sb})")
                        } else {
                            format!("(({sb}) != 0u ? ({sa} % {sb}) : 0u)")
                        }
                    }
                    BinOp::Idiv => {
                        if const_pos_b {
                            format!("({sa} / {sb})")
                        } else {
                            format!("(({sb}) != 0u ? ({sa} / {sb}) : 0u)")
                        }
                    }
                    BinOp::And => format!("({sa} & {sb})"),
                    BinOp::Or => format!("({sa} | {sb})"),
                    BinOp::Xor => format!("({sa} ^ {sb})"),
                    BinOp::Bitshift => format!("(int({sb}) >= 0 ? (int({sb}) >= 32 ? 0u : ({sa} << uint({sb}))) : (-int({sb}) >= 32 ? 0u : ({sa} >> uint(-int({sb})))))"),
                    _ => return None,
                });
            }
            Some(match op {
                BinOp::Add => format!("({sa} + {sb})"),
                BinOp::Sub => format!("({sa} - {sb})"),
                BinOp::Mul => format!("({sa} * {sb})"),
                BinOp::Div => format!("({sa} / {sb})"),
                BinOp::Idiv => format!("ps_idiv({sa}, {sb})"),
                BinOp::Mod => format!("ps_mod({sa}, {sb})"),
                BinOp::Exp => format!("pow({sa}, {sb})"),
                BinOp::Atan => format!("ps_atan({sa}, {sb})"),
                BinOp::Eq => format!("(({sa}) == ({sb}) ? 1.0f : 0.0f)"),
                BinOp::Ne => format!("(({sa}) != ({sb}) ? 1.0f : 0.0f)"),
                BinOp::Lt => format!("(({sa}) < ({sb}) ? 1.0f : 0.0f)"),
                BinOp::Le => format!("(({sa}) <= ({sb}) ? 1.0f : 0.0f)"),
                BinOp::Gt => format!("(({sa}) > ({sb}) ? 1.0f : 0.0f)"),
                BinOp::Ge => format!("(({sa}) >= ({sb}) ? 1.0f : 0.0f)"),
                BinOp::And => format!("float(int({sa}) & int({sb}))"),
                BinOp::Or => format!("float(int({sa}) | int({sb}))"),
                BinOp::Xor => format!("float(int({sa}) ^ int({sb}))"),
                BinOp::Bitshift => format!("ps_bitshift({sa}, {sb})"),
            })
        }
    }
}

fn exec_stmts_cpu(stmts: &[Stmt], regs: &mut [f64], tmp: &mut Vec<f64>) {
    for st in stmts {
        match st {
            Stmt::Assign(assigns) => {
                if tmp.len() < assigns.len() {
                    tmp.resize(assigns.len(), 0.0);
                }
                for (k, (_, e)) in assigns.iter().enumerate() {
                    tmp[k] = eval_expr_cpu(e, regs, &[0; 4]);
                }
                for (k, (r, _)) in assigns.iter().enumerate() {
                    regs[*r as usize] = tmp[k];
                }
            }
            Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if eval_expr_cpu(cond, regs, &[0; 4]) != 0.0 {
                    exec_stmts_cpu(then_body, regs, tmp);
                } else if !else_body.is_empty() {
                    exec_stmts_cpu(else_body, regs, tmp);
                }
            }
            Stmt::Repeat { count, body } => {
                let all_ifs = !body.is_empty()
                    && body.iter().all(|s| {
                        matches!(s, Stmt::If { else_body, .. } if else_body.is_empty())
                    });
                if all_ifs {
                    for _ in 0..*count {
                        let mut changed = false;
                        for s in body {
                            if let Stmt::If { cond, then_body, .. } = s {
                                if eval_expr_cpu(cond, regs, &[0; 4]) != 0.0 {
                                    changed = true;
                                    exec_stmts_cpu(then_body, regs, tmp);
                                }
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                } else {
                    for _ in 0..*count {
                        exec_stmts_cpu(body, regs, tmp);
                    }
                }
            }
            Stmt::TableLoop {
                skeletons, rows, ..
            } => {
                for row in rows {
                    let sk = &skeletons[row[0] as usize];
                    if tmp.len() < sk.len() {
                        tmp.resize(sk.len(), 0.0);
                    }
                    for (k, (_, e)) in sk.iter().enumerate() {
                        tmp[k] = eval_expr_cpu(e, regs, row);
                    }
                    for (k, (r, _)) in sk.iter().enumerate() {
                        regs[*r as usize] = tmp[k];
                    }
                }
            }
        }
    }
}

fn eval_expr_cpu(e: &Expr, regs: &[f64], row: &[i32; 4]) -> f64 {
    const D2R: f64 = std::f64::consts::PI / 180.0;
    const R2D: f64 = 180.0 / std::f64::consts::PI;
    match e {
        Expr::Const(c) => *c,
        Expr::Reg(r) if *r >= PARAM_BASE => row[(*r - PARAM_BASE + 1) as usize] as f64,
        Expr::Reg(r) => regs[*r as usize],
        Expr::Unary(op, a) => {
            let x = eval_expr_cpu(a, regs, row);
            match op {
                UnOp::Abs => x.abs(),
                UnOp::Neg => -x,
                UnOp::Sqrt => x.max(0.0).sqrt(),
                UnOp::Sin => (x * D2R).sin(),
                UnOp::Cos => (x * D2R).cos(),
                UnOp::Ln => x.ln(),
                UnOp::Log => x.log10(),
                UnOp::Floor => x.floor(),
                UnOp::Ceil => x.ceil(),
                UnOp::Round => (x + 0.5).floor(),
                UnOp::Trunc => x.trunc(),
                UnOp::Not => if x == 0.0 { 1.0 } else { 0.0 },
                UnOp::BitNot => (!(x.trunc() as i64)) as f64,
            }
        }
        Expr::Binary(op, a, b) => {
            let x = eval_expr_cpu(a, regs, row);
            let y = eval_expr_cpu(b, regs, row);
            match op {
                BinOp::Add => x + y,
                BinOp::Sub => x - y,
                BinOp::Mul => x * y,
                BinOp::Div => if y != 0.0 { x / y } else { 0.0 },
                BinOp::Idiv => {
                    let yi = y.trunc() as i64;
                    if yi != 0 { (x.trunc() as i64).wrapping_div(yi) as f64 } else { 0.0 }
                }
                BinOp::Mod => {
                    let yi = y.trunc() as i64;
                    if yi != 0 { (x.trunc() as i64).wrapping_rem(yi) as f64 } else { 0.0 }
                }
                BinOp::Exp => x.powf(y),
                BinOp::Atan => {
                    let mut a = x.atan2(y) * R2D;
                    if a < 0.0 { a += 360.0; }
                    a
                }
                BinOp::Eq => if x == y { 1.0 } else { 0.0 },
                BinOp::Ne => if x != y { 1.0 } else { 0.0 },
                BinOp::Lt => if x < y { 1.0 } else { 0.0 },
                BinOp::Le => if x <= y { 1.0 } else { 0.0 },
                BinOp::Gt => if x > y { 1.0 } else { 0.0 },
                BinOp::Ge => if x >= y { 1.0 } else { 0.0 },
                BinOp::And => ((x as i64) & (y as i64)) as f64,
                BinOp::Or => ((x as i64) | (y as i64)) as f64,
                BinOp::Xor => ((x as i64) ^ (y as i64)) as f64,
                BinOp::Bitshift => {
                    let xi = x as i32;
                    let si = y as i32;
                    if (0..32).contains(&si) { xi.wrapping_shl(si as u32) as f64 }
                    else if (-31..0).contains(&si) { ((xi as u32) >> ((-si) as u32)) as i32 as f64 }
                    else { 0.0 }
                }
            }
        }
    }
}

/// Keep HashMap import available for future CSE/GVN passes.
#[allow(dead_code)]
fn _unused_map() -> HashMap<u16, u16> {
    HashMap::new()
}
