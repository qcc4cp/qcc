# python3
"""Example: Feynman path-sum simulation of a circuit.

The other algorithms in this directory evolve the full state vector: each
gate updates all 2^n amplitudes, as in apply1() in lib/xgates.cc. Here we
compute a single amplitude <y|U|x> of the circuit U = U_g ... U_2 U_1 as a
sum over paths instead. A path is a sequence of basis states
x = z_0, z_1, ..., z_g = y, the basis state after each gate. Inserting the
identity sum_z |z><z| between the gates gives

  <y|U|x> = sum over all paths of <z_g|U_g|z_g-1> ... <z_1|U_1|z_0>

A gate on qubit q only changes bit q, so a path has at most two successors
per gate. Diagonal gates (z, s, t, rz, u1, cz, cu1) and permutations (x, y,
cx) have one successor and only change the weight of the path. Gates like
h, v, rx and ry split a path in two. With m such splitting gates there are
at most 2^m paths. Paths that end in the same basis state add up and can
cancel, which is interference.

The run time is exponential in the number of splitting gates, but it does
not depend on the number of qubits. The memory is tiny: the depth-first
walk keeps one open branch per splitting gate of the current path.
"""

import math
import random

from absl import app

from src.lib import circuit


def gates_from_ir(qc_ir, nbits: int):
  """Turn the IR of a circuit into a list of gates for the path sum.

  A gate is a tuple (name, target mask, control mask, 2x2 matrix). As
  everywhere in qcc, qubit 0 is the most significant bit of a basis state.
  Circuits only record their IR when they are made with eager=False.
  """

  def mask(qubit: int) -> int:
    return 1 << (nbits - 1 - qubit)

  gates = []
  for node in qc_ir.gates:
    if not node.is_gate():  # Skip sections, they only group gates.
      continue
    u = [[complex(node.gate[row, col]) for col in range(2)]
         for row in range(2)]
    if node.is_single():
      gates.append((node.name, mask(node.idx0), 0, u))
    else:
      gates.append((node.name, mask(node.idx1), mask(node.ctl), u))
  return gates


def branches(gate, z: int):
  """Yield each basis state z' with <z'|gate|z> != 0, and that element."""

  _, tmask, cmask, u = gate
  if (z & cmask) != cmask:  # The control is |0>, the gate is the identity.
    yield z, 1
    return
  b = 1 if z & tmask else 0  # Value of the target bit in z.
  if u[0][b] != 0:
    yield z & ~tmask, u[0][b]  # Target bit becomes 0.
  if u[1][b] != 0:
    yield z | tmask, u[1][b]  # Target bit becomes 1.


def splits(gate) -> bool:
  """True if the gate can split a path, i.e., a column has two non-zeros."""

  u = gate[3]
  return any(u[0][b] != 0 and u[1][b] != 0 for b in range(2))


def paths(gates, x: int):
  """Walk all paths that start in basis state x, depth first.

  Yields the final basis state and the weight of each path. The stack
  holds at most one open branch per splitting gate on the current path.
  """

  stack = [(0, x, 1)]  # Gates applied so far, basis state, path weight.
  while stack:
    k, z, weight = stack.pop()
    if k == len(gates):  # A complete path.
      yield z, weight
      continue
    for z_next, u in branches(gates[k], z):
      stack.append((k + 1, z_next, weight * u))


def amplitude(gates, x: int, y: int) -> complex:
  """<y|U|x> is the sum of the weights of all paths from x that end in y."""

  return complex(sum(weight for z, weight in paths(gates, x) if z == y))


def print_paths(gates, nbits: int, x: int):
  """Print every path that starts in basis state x, with its weight."""

  def walk(k, z, weight, history):
    if k == len(gates):
      print(f'  {history}   weight {complex(weight):+.3f}')
      return
    for z_next, u in branches(gates[k], z):
      walk(k + 1, z_next, weight * u,
           f'{history} -{gates[k][0]}-> {z_next:0{nbits}b}')

  walk(0, x, 1, f'{x:0{nbits}b}')


def example_paths():
  """All paths of a small circuit, and how they interfere."""

  qc = circuit.qc('paths', eager=False)
  qc.reg(2)
  qc.h(0)
  qc.t(0)
  qc.h(0)
  qc.cx(0, 1)
  gates = gates_from_ir(qc.ir, 2)

  print('Paths of h(0) t(0) h(0) cx(0, 1), starting in |00>:')
  print_paths(gates, 2, 0)

  print('Sum over paths vs. state vector:')
  qc.run()  # Apply the recorded gates to the state vector.
  for y in range(4):
    print(f'  <{y:02b}|U|00> = {amplitude(gates, 0, y):+.3f}   '
          f'state vector: {complex(qc.psi[y]):+.3f}')


def random_circuit(nbits: int, ngates: int):
  """Make a non-eager circuit of random gates from qcc's gate set."""

  qc = circuit.qc('random', eager=False)
  qc.reg(nbits)
  kinds = 2 if nbits == 1 else 4 if nbits == 2 else 5
  for _ in range(ngates):
    q = random.sample(range(nbits), min(nbits, 3))
    angle = random.uniform(-math.pi, math.pi)
    kind = random.randrange(kinds)
    if kind == 0:
      name = random.choice(['h', 's', 't', 'v', 'x', 'y', 'z', 'yroot',
                            'sdag', 'tdag'])
      getattr(qc, name)(q[0])
    elif kind == 1:
      name = random.choice(['rx', 'ry', 'rz', 'u1'])
      getattr(qc, name)(q[0], angle)
    elif kind == 2:
      name = random.choice(['cx', 'cy', 'cz', 'ch', 'cs', 'ct', 'cv'])
      getattr(qc, name)(q[0], q[1])
    elif kind == 3:
      name = random.choice(['crx', 'cry', 'crz', 'cu1'])
      getattr(qc, name)(q[0], q[1], angle)
    else:
      qc.ccx(q[0], q[1], q[2])
  return qc


def verify(ncircuits: int):
  """Compare the path sum with the state vector on random circuits."""

  max_err = 0.0
  for _ in range(ncircuits):
    # The walk takes up to 2^m steps for m splitting gates, keep m small.
    while True:
      nbits = random.randint(1, 5)
      qc = random_circuit(nbits, random.randint(1, 12))
      gates = gates_from_ir(qc.ir, nbits)
      if sum(splits(gate) for gate in gates) <= 12:
        break
    qc.run()

    # One walk gives all amplitudes, as every path ends in some y.
    sums = [0] * 2**nbits
    for z, weight in paths(gates, 0):
      sums[z] += weight
    for y in range(2**nbits):
      max_err = max(max_err, abs(sums[y] - complex(qc.psi[y])))
  if max_err > 1e-5:
    raise AssertionError(f'Path sum differs from state vector: {max_err}')
  print(f'Random circuits: {ncircuits}, all amplitudes match the state '
        f'vector, max error {max_err:.1e}')


def example_large(nbits: int):
  """The circuit of example_paths(), spread across nbits qubits."""

  # There is no qc.reg() here, a state vector of 2^nbits amplitudes would
  # not fit into memory. A non-eager circuit only records the gates.
  qc = circuit.qc('large', eager=False)
  qc.h(0)
  for q in range(nbits - 1):  # Makes (|00...0> + |11...1>) / sqrt(2).
    qc.cx(q, q + 1)
  qc.t(nbits - 1)
  for q in reversed(range(nbits - 1)):
    qc.cx(q, q + 1)
  qc.h(0)
  gates = gates_from_ir(qc.ir, nbits)

  npaths = sum(1 for _ in paths(gates, 0))
  nsplit = sum(splits(gate) for gate in gates)
  print(f'{nbits} qubits, {len(gates)} gates, {nsplit} of them split paths, '
        f'{npaths} paths:')
  for label, y in (('00...0', 0), ('10...0', 1 << (nbits - 1))):
    print(f'  <{label}|U|00...0> = {amplitude(gates, 0, y):+.3f}')


def main(argv):
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')

  example_paths()
  verify(200)
  example_large(100)


if __name__ == '__main__':
  app.run(main)
