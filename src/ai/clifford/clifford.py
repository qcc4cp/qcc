# python3
"""Example: Simulate Clifford circuits with a stabilizer tableau.

The other algorithms in this directory evolve the full state vector of 2^n
amplitudes. Circuits made only of Clifford gates (h, s, cx, and the gates
built from them, like x, y, z, sdag, cy, and cz) allow a much smaller
description. The state of such a circuit is a stabilizer state: it is the
only state that n Pauli strings, its stabilizers, leave unchanged. If a
Pauli string P stabilizes |psi>, then C P C^dagger stabilizes C|psi>, and a
Clifford gate C turns every Pauli string into another Pauli string. So the
simulator only has to update n Pauli strings of n letters each.

This is the tableau method of Aaronson and Gottesman (2004),
https://arxiv.org/abs/quant-ph/0406196. Besides the n stabilizers, the
tableau holds n destabilizers, which make measurements fast.
"""

import random

from absl import app
import numpy as np

from src.lib import circuit
from src.lib import ops


def multiply(p1, p2):
  """Return the product P1 P2 of two commuting Pauli strings.

  A Pauli string is a tuple (x, z, r). Bit q of x is set if the string has an
  X or a Y on qubit q, bit q of z is set if it has a Z or a Y on qubit q, and
  r is 1 for a minus sign and 0 for a plus sign.
  """

  x1, z1, r1 = p1
  x2, z2, r2 = p2

  # Qubits where the product of the two letters gets a factor i or -i:
  #   XY = iZ, YZ = iX, ZX = iY  and  YX = -iZ, ZY = -iX, XZ = -iY.
  plus = (x1 & ~z1 & x2 & z2) | (x1 & z1 & ~x2 & z2) | (~x1 & z1 & x2 & ~z2)
  minus = (x1 & ~z1 & ~x2 & z2) | (x1 & z1 & x2 & ~z2) | (~x1 & z1 & x2 & z2)

  # The sign of the product is (-1)^r1 (-1)^r2 i^(#plus - #minus) = i^k.
  k = 2 * r1 + 2 * r2 + plus.bit_count() - minus.bit_count()
  assert k % 2 == 0, 'The Pauli strings anticommute.'
  return x1 ^ x2, z1 ^ z2, (k // 2) % 2


def commute(p1, p2) -> bool:
  """True if the two Pauli strings commute."""

  # Two letters anticommute if they are different and neither is I. Two
  # strings commute if an even number of their letters anticommute.
  x1, z1, _ = p1
  x2, z2, _ = p2
  return ((x1 & z2) ^ (z1 & x2)).bit_count() % 2 == 0


class Tableau:
  """The stabilizer tableau of nbits qubits, starting in |00...0>.

  rows[0:n] are the destabilizers, rows[n:2n] the stabilizers. Each row is a
  Pauli string (x, z, r). As everywhere in qcc, qubit 0 is the most
  significant bit of x and z.
  """

  def __init__(self, nbits: int):
    self.nbits = nbits
    destabilizers = [(self.mask(q), 0, 0) for q in range(nbits)]  # X on q.
    stabilizers = [(0, self.mask(q), 0) for q in range(nbits)]  # Z on q.
    self.rows = destabilizers + stabilizers

  def mask(self, qubit: int) -> int:
    return 1 << (self.nbits - 1 - qubit)

  def letters(self, row) -> str:
    """A Pauli string as text, for example '+XZ' or '-YI'."""

    x, z, r = row
    text = '-' if r else '+'
    for q in range(self.nbits):
      m = self.mask(q)
      text += 'IXZY'[(1 if x & m else 0) + (2 if z & m else 0)]
    return text

  def __str__(self):
    n = self.nbits
    return ('destabilizers: ' +
            ' '.join(self.letters(row) for row in self.rows[:n]) +
            '\nstabilizers:   ' +
            ' '.join(self.letters(row) for row in self.rows[n:]))

  # --- Gates ------------------------------------------------------------
  # A gate C replaces every row P with C P C^dagger.

  def h(self, a: int):
    """Hadamard gate on qubit a: X -> Z, Z -> X, Y -> -Y."""

    m = self.mask(a)
    for i, (x, z, r) in enumerate(self.rows):
      if x & m and z & m:  # Y -> -Y.
        r ^= 1
      if (x ^ z) & m:  # X <-> Z: swap the x and z bits of qubit a.
        x, z = x ^ m, z ^ m
      self.rows[i] = (x, z, r)

  def s(self, a: int):
    """Phase gate S on qubit a: X -> Y, Y -> -X, Z -> Z."""

    m = self.mask(a)
    for i, (x, z, r) in enumerate(self.rows):
      if x & m:
        if z & m:  # Y -> -X.
          r ^= 1
        z ^= m  # X -> Y and Y -> X.
      self.rows[i] = (x, z, r)

  def cx(self, a: int, b: int):
    """CNOT, control a, target b: XI -> XX, IX -> IX, ZI -> ZI, IZ -> ZZ."""

    ma, mb = self.mask(a), self.mask(b)
    for i, (x, z, r) in enumerate(self.rows):
      if x & ma and z & mb and bool(x & mb) == bool(z & ma):
        r ^= 1  # The two cases XZ -> -YY and YY -> -XZ.
      if x & ma:
        x ^= mb  # An X on the control spreads to the target.
      if z & mb:
        z ^= ma  # A Z on the target spreads to the control.
      self.rows[i] = (x, z, r)

  def pauli_x(self, a: int):
    """X gate on qubit a: X -> X, Y -> -Y, Z -> -Z."""

    m = self.mask(a)
    self.rows = [(x, z, r ^ (1 if z & m else 0)) for x, z, r in self.rows]

  def pauli_y(self, a: int):
    """Y gate on qubit a: X -> -X, Y -> Y, Z -> -Z."""

    m = self.mask(a)
    self.rows = [(x, z, r ^ (1 if (x ^ z) & m else 0))
                 for x, z, r in self.rows]

  def pauli_z(self, a: int):
    """Z gate on qubit a: X -> -X, Y -> -Y, Z -> Z."""

    m = self.mask(a)
    self.rows = [(x, z, r ^ (1 if x & m else 0)) for x, z, r in self.rows]

  def apply1(self, name: str, a: int):
    """Apply the single-qubit gate called name in qcc's IR."""

    if name == 'h':
      self.h(a)
    elif name == 's':
      self.s(a)
    elif name == 'sdag':  # S^dagger = S^3, because S^4 = I.
      self.s(a)
      self.s(a)
      self.s(a)
    elif name == 'x':
      self.pauli_x(a)
    elif name == 'y':
      self.pauli_y(a)
    elif name == 'z':
      self.pauli_z(a)
    else:
      raise ValueError(f'Not a Clifford gate: {name}')

  def applyc(self, name: str, a: int, b: int):
    """Apply the controlled gate called name, with control a and target b."""

    if name == 'cx':
      self.cx(a, b)
    elif name == 'cz':  # CZ = (I x H) CX (I x H).
      self.h(b)
      self.cx(a, b)
      self.h(b)
    elif name == 'cy':  # CY = (I x S) CX (I x S^dagger).
      self.apply1('sdag', b)
      self.cx(a, b)
      self.s(b)
    else:
      raise ValueError(f'Not a Clifford gate: c{name}')

  # --- Measurement ------------------------------------------------------

  def anticommuting(self, a: int):
    """The first stabilizer that anticommutes with Z on qubit a, or None.

    A Pauli string anticommutes with Z on qubit a if it has an X or a Y on
    qubit a. Measuring qubit a has a random outcome if there is such a
    stabilizer, and a fixed outcome otherwise.
    """

    m = self.mask(a)
    return next((i for i in range(self.nbits, 2 * self.nbits)
                 if self.rows[i][0] & m), None)

  def measure(self, a: int) -> int:
    """Measure qubit a, update the tableau, and return 0 or 1."""

    n, m = self.nbits, self.mask(a)
    p = self.anticommuting(a)
    if p is None:
      # Every stabilizer commutes with Z on qubit a, so +Z_a or -Z_a is a
      # product of stabilizers. Stabilizer i is part of the product if
      # destabilizer i anticommutes with Z_a. The sign is the outcome.
      product = (0, 0, 0)
      for i in range(n):
        if self.rows[i][0] & m:
          product = multiply(self.rows[n + i], product)
      assert product[:2] == (0, m), 'The product is not +Z_a or -Z_a.'
      return product[2]

    # Stabilizer p anticommutes with Z_a, so the outcome is random. First,
    # make all other rows commute with Z_a by multiplying them with row p.
    for i in range(2 * n):
      if i not in (p, p - n) and self.rows[i][0] & m:
        self.rows[i] = multiply(self.rows[p], self.rows[i])

    # Row p becomes a destabilizer, and +Z_a or -Z_a a new stabilizer.
    outcome = random.randint(0, 1)
    self.rows[p - n] = self.rows[p]
    self.rows[p] = (0, m, outcome)
    return outcome


def tableau_from_ir(qc_ir, nbits: int) -> Tableau:
  """Run the gates in the IR of a circuit on a tableau for |00...0>."""

  tab = Tableau(nbits)
  for node in qc_ir.gates:
    if node.is_single():
      tab.apply1(node.name, node.idx0)
    elif node.is_ctl():
      tab.applyc(node.name, node.ctl, node.idx1)
  return tab


# --- Checks against qcc's state vector -----------------------------------


def pauli_matrix(tab: Tableau, row) -> np.ndarray:
  """The 2^n x 2^n matrix of a Pauli string, to check small examples."""

  i, x, y, z = ops.Pauli()
  matrix = np.array([[1.0]])
  for letter in tab.letters(row)[1:]:
    matrix = np.kron(matrix, {'I': i, 'X': x, 'Y': y, 'Z': z}[letter])
  return -matrix if row[2] else matrix


def stabilizer_error(tab: Tableau, psi) -> float:
  """The largest entry of S psi - psi, over all stabilizers S."""

  return max(np.max(np.abs(pauli_matrix(tab, row) @ psi - psi))
             for row in tab.rows[tab.nbits:])


def invariants_hold(tab: Tableau) -> bool:
  """True if destabilizer i anticommutes with stabilizer i, and only that."""

  n = tab.nbits
  for i in range(2 * n):
    for j in range(i + 1, 2 * n):
      if commute(tab.rows[i], tab.rows[j]) == (j == i + n):
        return False
  return True


def example_bell():
  """The Bell state, gate by gate, and two measurements."""

  tab = Tableau(2)
  print('Start in |00>:')
  print(tab)
  tab.h(0)
  print('After h(0):')
  print(tab)
  tab.cx(0, 1)
  print('After cx(0, 1):')
  print(tab)

  # The same circuit in qcc, to check the stabilizers.
  qc = circuit.qc('bell', eager=False)
  qc.reg(2)
  qc.h(0)
  qc.cx(0, 1)
  qc.run()
  print('Largest error of S psi = psi for the stabilizers: '
        f'{stabilizer_error(tab, qc.psi):.1e}')

  print(f'Measure qubit 0: {tab.measure(0)}')
  print(tab)
  print(f'Measure qubit 1: {tab.measure(1)}')
  print(tab)


def random_circuit(nbits: int, ngates: int):
  """Make a non-eager circuit of random Clifford gates."""

  qc = circuit.qc('random', eager=False)
  qc.reg(nbits)
  for _ in range(ngates):
    if nbits == 1 or random.random() < 0.5:
      name = random.choice(['h', 's', 'sdag', 'x', 'y', 'z'])
      getattr(qc, name)(random.randrange(nbits))
    else:
      a, b = random.sample(range(nbits), 2)
      name = random.choice(['cx', 'cy', 'cz', 'swap'])
      getattr(qc, name)(a, b)
  return qc


def verify(ncircuits: int):
  """Compare the tableau with the state vector on random circuits."""

  max_err = 0.0
  for _ in range(ncircuits):
    nbits = random.randint(1, 5)
    qc = random_circuit(nbits, random.randint(1, 20))
    tab = tableau_from_ir(qc.ir, nbits)
    qc.run()
    max_err = max(max_err, stabilizer_error(tab, qc.psi))

    # Measure all qubits in a random order. For a stabilizer state, the
    # probability of each outcome is 1/2 if the outcome is random, else 1.
    for a in random.sample(range(nbits), nbits):
      p0, _ = qc.measure_bit(a, 0, collapse=False)
      expected = 0.5 if tab.anticommuting(a) is not None else 1.0
      outcome = tab.measure(a)
      p = p0 if outcome == 0 else 1 - p0
      if abs(p - expected) > 1e-5:
        raise AssertionError(f'Outcome {outcome} has probability {p}.')

      # Collapse qcc's state to the same outcome and check again.
      qc.measure_bit(a, outcome, collapse=True)
      max_err = max(max_err, stabilizer_error(tab, qc.psi))
      if not invariants_hold(tab):
        raise AssertionError('Tableau invariants violated.')
  if max_err > 1e-5:
    raise AssertionError(f'Stabilizers do not match the state: {max_err}')
  print(f'Random circuits: {ncircuits}, all stabilizers and measurements '
        f'match the state vector, max error {max_err:.1e}')


def example_ghz(nbits: int):
  """A GHZ state on nbits qubits. Measuring gives all 0 or all 1."""

  qc = circuit.qc('ghz', eager=False)  # No qc.reg(), see feynman.py.
  qc.h(0)
  for q in range(nbits - 1):
    qc.cx(q, q + 1)
  tab = tableau_from_ir(qc.ir, nbits)
  outcomes = [tab.measure(q) for q in range(nbits)]
  print(f'GHZ state on {nbits} qubits, measured {outcomes.count(0)} zeros '
        f'and {outcomes.count(1)} ones')


def main(argv):
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')

  example_bell()
  verify(200)
  example_ghz(1000)


if __name__ == '__main__':
  app.run(main)
