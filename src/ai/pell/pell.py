# Pell's equation x^2 - d y^2 = 1 and Hallgren's quantum algorithm.
#
# Pell's equation asks for integers x, y > 0 with x^2 - d y^2 = 1, for a
# positive integer d that is not a perfect square. All solutions are powers
# of a smallest (fundamental) solution, which can have a huge number of
# digits, even for small d (d = 61 has x = 1766319049). It is enough to find
# the regulator R = ln(x + y sqrt(d)) with a precision of about 1 / 2, as
# the solution can then be recovered with the cycle of reduced ideals.
#
# The key facts, in the notation of the code below:
#
#  - The reduced principal ideals I_0 = O, I_1, ... of Z[sqrt(d)] form a
#    finite cycle of length m. They are found with the continued fraction
#    of sqrt(d). Each ideal I_j has a generator theta_j = x_j + y_j sqrt(d)
#    and a distance delta_j = ln(theta_j) from O.
#  - Going around the whole cycle takes a distance R' (the regulator of the
#    fundamental unit, which is R or R / 2, depending on the norm of the
#    unit). At this distance, we are back at the ideal O.
#  - Hence the function h(x) = (I_j, x - delta_j), for the last ideal I_j
#    with delta_j <= x, is periodic with the period R'. It is not periodic
#    on the integers, so we use a grid with 'grid' points per unit of
#    distance and look at f(k) = (I_j, floor(k - grid * delta_j)), which is
#    almost periodic, with the period S = grid * R'.
#
# The algorithm is the same as for order finding:
#
#  0. Classically compute the table of f(k), for k < size = 2^nbits.
#  1. Put a register of nbits qubits into a superposition of all k.
#  2. Compute f(k) into a second register (here with a table lookup).
#  3. Apply the inverse QFT to the first register.
#  4. Measure. The results c are close to multiples of size / S.
#  5. With two results c1, c2, the continued fraction of c1 / c2 gives k / l,
#     with c1 ~ k size / S and c2 ~ l size / S.
#  6. S ~ k size / c1 is a candidate for the period. Check it classically
#     by walking along the cycle of ideals, which gives the unit.
#  7. If the unit has norm -1, square it to get a solution of Pell's
#     equation.
#
# A result can be 0, it can be far away from a multiple of size / S, or k
# and l can have a common factor. Then we try another pair of measurements.
#
# The simulation computes the probabilities of all results c from the state
# vector and draws the two measurements from them. The state vector has
# 2^qubits amplitudes, which limits the size of the problem.

import math
from typing import Iterator, List, Optional, Tuple

from absl import app
from absl import flags
import numpy as np

from src import order_finding
from src.lib import circuit
from src.lib import helper

# The number of qubits is 2 * nbits - 1, plus the qubits for the function
# value (typically 4 to 6). The size q = 2^nbits of the QFT must be larger
# than 3 S^2 for S = grid * R', and the grid must not be too coarse (the
# values below have S between 7 and 12). In general, there is an upper
# bound for R' that only depends on d. For the small simulation we have to
# pick the values by hand.
#
# Good values to try are:
#   d=7,  grid=3, nbits=8  (20 qubits) R' = 2.77, x=8,    y=3
#   d=13, grid=2, nbits=8  (20 qubits) R' = 3.58, x=649,  y=180  (norm -1)
#   d=2,  grid=9, nbits=8  (19 qubits) R' = 0.88, x=3,    y=2    (norm -1)
#   d=6,  grid=4, nbits=8  (19 qubits) R' = 2.29, x=5,    y=2
#   d=13, grid=3, nbits=9  (23 qubits)
#   d=19, grid=2, nbits=9  (23 qubits) R' = 5.83, x=170,  y=39
#   d=29, grid=2, nbits=9  (23 qubits) R' = 4.94, x=9801, y=1820 (norm -1)
#
flags.DEFINE_integer('d', 13, 'Solve x^2 - d y^2 = 1.')
flags.DEFINE_integer('grid', 2, 'Number of grid points per unit of distance.')
flags.DEFINE_integer('nbits', 8, 'Number of qubits for the QFT.')
flags.DEFINE_integer('shots', 16, 'Maximum number of pairs of measurements.')


def reduced_ideals(d: int) -> Iterator[Tuple[Tuple[int, int], float, int, int]]:
  """Generate the reduced principal ideals of Z[sqrt(d)], with distances."""

  # This is the continued fraction expansion of sqrt(d), as described in
  # section 'The Reduced Ideals' above. For each step j we yield:
  #
  #   (Q_j, P_j mod Q_j):  The name of the ideal I_j. O has the name (1, 0).
  #   delta_j:             The distance of I_j, which is ln(theta_j).
  #   x_j, y_j:            The generator theta_j = x_j + y_j sqrt(d).
  #
  # The generator never stops, it keeps going around the cycle of ideals.
  # It is not required to know the length of the cycle, or the regulator.
  #
  # The numbers x_j and y_j grow exponentially with j. Python's integers
  # are exact for any size. We do not compute the distance as ln(x + y
  # sqrt(d)) but add up the logarithms of the factors in property (2),
  # which are small numbers.
  root = math.sqrt(d)
  a0 = math.isqrt(d)

  # Step j = 0: alpha_0 = sqrt(d) = (0 + sqrt(d)) / 1, theta_0 = 1.
  p, q, delta = 0, 1, 0.0
  x, y, x_prev, y_prev = 1, 0, 0, 1
  while True:
    yield (q, p % q), delta, x, y
    # The next term of the continued fraction, a_j = floor(alpha_j).
    a = (a0 + p) // q

    # The next convergent x / y, which gives theta_{j+1} = x + y sqrt(d).
    x, x_prev = a * x + x_prev, x
    y, y_prev = a * y + y_prev, y

    # The next alpha_{j+1} = (P_{j+1} + sqrt(d)) / Q_{j+1}. On the way we
    # get the factor (P_{j+1} + sqrt(d)) / Q_j from theta_j to theta_{j+1},
    # its logarithm is the distance from I_j to I_{j+1}.
    p_next = a * q - p
    delta += math.log((p_next + root) / q)
    p, q = p_next, (d - p_next * p_next) // q


def make_f(d: int, grid: int, size: int) -> List[Tuple[Tuple[int, int], int]]:
  """Step 0: Compute f(k) = (I_j, floor(k - grid * delta_j)) for k < size."""

  # For each k we need the last ideal I_j with grid * delta_j <= k. We
  # walk along the cycle of ideals with baby steps, and move on to the next
  # ideal whenever k has reached its (scaled) distance.
  #
  # Note that the distances keep increasing as we go around the cycle
  # several times. The second part of f(k) is the distance from the ideal
  # to k. This distance is the same in each round, up to the rounding. We
  # never have to compute k 'modulo the period', which we don't know.
  #
  # This takes time linear in size. See section 'On the Function f in the
  # Circuit' on how to compute a single f(k) in polynomial time.
  f = []
  ideals = reduced_ideals(d)
  ideal, delta, _, _ = next(ideals)
  ideal_next, delta_next, _, _ = next(ideals)
  for k in range(size):
    while grid * delta_next <= k:
      ideal, delta = ideal_next, delta_next
      ideal_next, delta_next, _, _ = next(ideals)
    f.append((ideal, math.floor(k - grid * delta)))
  return f


def find_unit(d: int, dist: float, tol: float) -> Optional[Tuple[int, int]]:
  """Step 6: Return the unit x + y sqrt(d) if O is the ideal at dist."""

  # A number dist is a period of h(x) if and only if we are back at the
  # ideal O after walking a distance of dist. We allow for an error of tol,
  # as dist is only an approximation. If we find O, its generator x + y
  # sqrt(d) is a unit with ln(x + y sqrt(d)) ~ dist.
  #
  # This walks along the ideals with baby steps, where a giant step
  # computation would be used in general. Also, in general, the unit is
  # too large to be written down, and only its logarithm is computed.
  for ideal, delta, x, y in reduced_ideals(d):
    if delta > dist + tol:
      return None
    if ideal == (1, 0) and delta > 0 and delta >= dist - tol:
      return x, y


def convergents(num: int, den: int) -> Iterator[Tuple[int, int]]:
  """Step 5: Generate the convergents k / l of the fraction num / den."""

  # This is the continued fraction expansion again, now for a fraction, for
  # which it is the Euclidean algorithm. The convergents are found with
  # the same recurrence as x_j and y_j above. They are the best rational
  # approximations of num / den with small denominators, and the last one
  # is num / den itself, in lowest terms.
  k, k_prev, l, l_prev = 1, 0, 0, 1
  while den:
    a = num // den
    num, den = den, num - a * den
    k, k_prev = a * k + k_prev, k
    l, l_prev = a * l + l_prev, l
    yield k, l


def find_regulator(d: int, grid: int, size: int,
                   c1: int, c2: int) -> Optional[Tuple[float, int, int]]:
  """Steps 5 and 6: Find regulator and unit from two measurements."""

  # The function f() has real values (it is not complex), so the results c
  # and size - c have the same probability. These are the frequencies +k
  # and -k, a result c > size / 2 is close to size - k size / S. We map it
  # to the positive frequency.
  c1 = min(c1, size - c1)
  c2 = min(c2, size - c2)
  if c1 == 0 or c2 == 0:
    # The frequency 0 has no information on the period.
    return None

  # Step 5: We have c1 ~ k size / S and c2 ~ l size / S, hence k / l is
  # close to c1 / c2 and we find it as one of the convergents. We assume
  # that size > 3 S^2. This limits S, and with it k and l, which are
  # smaller than S.
  limit = math.sqrt(size / 3)
  for k, l in convergents(c1, c2):
    if k > limit or l > limit:
      break

    # Step 6: Each k gives a candidate S = k size / c1 for the period of
    # f(). The period of h() is the period of f(), divided by the grid.
    period = k * size / c1
    if period > limit + 1:
      continue

    # The measurement c1 is an integer. If it is off by 1 from the true
    # value of k size / S, then the period is off by k size / c1^2, which
    # is small for good measurements. We allow for an error of at most half
    # a grid point.
    tol = min(0.5, k * size / c1**2)
    unit = find_unit(d, period / grid, tol / grid)
    if not unit:
      continue

    # We found a period, but it could be a multiple of the smallest period
    # R'. Hence we also check period / 2, period / 3, and so on, smallest
    # first. Any unit of Z[sqrt(d)] larger than 1 is at least 1 + sqrt(2),
    # which limits the divisors.
    most = int((period + 0.5) / grid / math.log(1 + math.sqrt(2)))
    for divisor in range(most, 1, -1):
      smaller = find_unit(d, period / grid / divisor, tol / grid / divisor)
      if smaller:
        return period / grid / divisor, smaller[0], smaller[1]
    return period / grid, unit[0], unit[1]
  return None


def lookup(qc, addr, anc, out, values: List[int]) -> None:
  """Step 2: Circuit for |k>|0> -> |k>|values[k]>, for a table of values."""

  # Qubit addr[i] holds bit i of k, and out[i] gets bit i of values[k].
  #
  # The simple way to do this is a multi-controlled X-gate for each k and
  # each bit that is set in values[k], controlled by all the qubits of
  # addr, each one controlled by 0 or by 1, according to the bits of k.
  # Each of these gates needs about 2 * nbits Toffoli gates.
  #
  # It is cheaper to share the work between the k's. We walk down the
  # binary tree of the bits of k, most significant bit first. A node of the
  # tree at a given level stands for all the k that start with the same
  # prefix of upper bits:
  #
  #                        (root)
  #             bit 2:    0/    \1
  #             bit 1:  0/ \1  0/ \1
  #             bit 0:  /\ /\  /\ /\
  #                 k = 0 1 2 3 4 5 6 7
  #
  # Assume we have a qubit ctl for a node, which is |1> if the upper bits
  # of k are equal to the prefix of this node. With a Toffoli gate, where
  # the second control is controlled-by-0, we get a qubit
  #
  #    sel = ctl AND NOT bit
  #
  # which is |1> if k is in the left subtree. We use it as the ctl qubit
  # for the left child and recurse. When this returns, because of
  #
  #    (ctl AND NOT bit) XOR ctl = ctl AND bit,
  #
  # a single Controlled-Not from ctl turns sel into the control for the
  # right subtree. After that, a second Toffoli gate uncomputes sel, back
  # to |0>. At the leaves, the control is |1> for exactly one k, and each
  # bit of values[k] is written with a single Controlled-Not.
  #
  # This requires 2 Toffoli gates for each inner node of the tree, and one
  # ancilla qubit for each level, except for the root.
  def walk(level: int, ctl, prefix: int) -> None:
    if level < 0:
      # A leaf, with prefix == k. Write values[k], controlled by ctl.
      for idx, target in enumerate(out):
        if (values[prefix] >> idx) & 1:
          qc.cx(ctl, target)
      return

    bit = addr[level]
    if ctl is None:
      # At the root there is no prefix. The bit itself is the control for
      # the right subtree, and the negated bit for the left subtree.
      qc.x(bit)
      walk(level - 1, bit, 2 * prefix)
      qc.x(bit)
      walk(level - 1, bit, 2 * prefix + 1)
      return

    sel = anc[level]
    qc.ccx(ctl, [bit], sel)               # sel = ctl AND NOT bit
    walk(level - 1, sel, 2 * prefix)      # left subtree, bit is 0
    qc.cx(ctl, sel)                       # sel = ctl AND bit
    walk(level - 1, sel, 2 * prefix + 1)  # right subtree, bit is 1
    qc.ccx(ctl, bit, sel)                 # sel = 0

  assert len(values) == 2**len(addr), 'Invalid size of table.'
  assert len(anc) >= len(addr) - 1, 'Not enough ancilla qubits.'
  walk(len(addr) - 1, None, 0)


def main(argv):
  if len(argv) > 1:
    raise app.UsageError('Too many command-line arguments.')
  print("Pell's Equation.")

  d = flags.FLAGS.d
  grid = flags.FLAGS.grid
  nbits = flags.FLAGS.nbits
  size = 2**nbits
  if d < 2 or math.isqrt(d) ** 2 == d:
    raise app.UsageError('d must be a positive integer that is not a square.')
  if grid < 1 or nbits < 2:
    raise app.UsageError('grid must be at least 1, nbits at least 2.')

  f = make_f(d, grid, size)
  numbers = {}
  for ideal, _ in f:
    numbers.setdefault(ideal, len(numbers))
  ibits = max(1, (len(numbers) - 1).bit_length())
  dbits = max(1, max(dist for _, dist in f).bit_length())
  values = [numbers[ideal] + (dist << ibits) for ideal, dist in f]

  print('Pell: d = {}, grid = {}, n = {} -> qubits: {}, table: {}'
        .format(d, grid, nbits, 2 * nbits - 1 + ibits + dbits, size))
  qc = circuit.qc('pell')

  # Register for QFT. This reg will hold the resulting c-value. As in
  # order finding, qubit up[i] holds bit i of the number k.
  up = qc.reg(nbits)

  # Registers for the function value: The ideal and the distance to it.
  ideal = qc.reg(ibits)
  dist = qc.reg(dbits)

  # Aux register for the table lookup.
  aux = qc.reg(nbits - 1)

  # Step 1: Superposition of all k.
  qc.h(up)

  # Step 2: The function, computed for all k at once. In order finding,
  # this is the loop over the controlled modular multiplications.
  print('Compute...')
  lookup(qc, up, aux, list(ideal) + list(dist), values)

  # Step 3: The inverse QFT of the register with the k's, which
  # concentrates the probability at the multiples of size / S.
  order_finding.inverse_qft(qc, up, nbits, with_swaps=True)

  # Step 4: Measurement.
  #
  # We don't measure, we compute the probabilities of all the possible
  # results c, as in order finding: The probability of a state of the
  # register 'up' is the sum over all the states of the other registers.
  # 'up' is the first register, its qubits are the most significant bits
  # of the index of an amplitude, so we can reshape the probabilities into
  # a 2-d array and add up each row. The result c is the state of 'up' with
  # the bits in reverse order.
  print('Measurement...')
  probs = np.abs(np.asarray(qc.psi)) ** 2
  up_probs = probs.reshape(size, -1).sum(axis=1, dtype=np.float64)

  c_probs = np.zeros(size)
  for idx in range(size):
    bitslice = helper.val2bits(idx, nbits)[::-1]
    c_probs[helper.bits2val(bitslice)] = up_probs[idx]
  c_probs = c_probs / c_probs.sum()

  # The likely results are close to the multiples of size / S, and, for
  # the negative frequencies, to size minus these multiples.
  for c in np.nonzero(c_probs > 0.02)[0]:
    print('Final c: {:3d} phase: {:3f} prob: {:.3f}'
          .format(c, c / size, c_probs[c]))

  # Steps 5 and 6: The classical post-processing needs two measurements.
  #
  # We would run the circuit twice. Here we have all the probabilities and
  # can simply draw two samples from this distribution. Not every pair of
  # measurements leads to a result. A measurement can be 0, or not close
  # to a multiple of size / S. Or, as in order finding, k and l can have a
  # common factor. Then we draw another pair.
  result = None
  for _ in range(flags.FLAGS.shots):
    c1, c2 = (int(c) for c in np.random.choice(size, 2, p=c_probs))
    result = find_regulator(d, grid, size, c1, c2)
    if result:
      dist, x, y = result
      print('Measured c1: {:3d} c2: {:3d} -> period: {:.3f}'
            .format(c1, c2, dist))
      break
    print('Measured c1: {:3d} c2: {:3d} -> no result'.format(c1, c2))

  if not result:
    print('Could not find the regulator, try another grid or more nbits.')
    print(qc.stats())
    return

  # Step 7: From the fundamental unit to the solution.
  #
  # We found the fundamental unit eps = x + y sqrt(d) and an estimate for
  # R' = ln(eps). If eps has norm -1 we must square it to get a solution of
  # Pell's equation, which doubles the regulator:
  #
  #    (x + y sqrt(d))^2 = (x^2 + d y^2) + (2 x y) sqrt(d)
  norm = x * x - d * y * y
  assert norm in (1, -1), 'Incorrect unit.'
  print('Fundamental unit: {} + {} sqrt({}), norm: {}'.format(x, y, d, norm))
  if norm == -1:
    x, y = x * x + d * y * y, 2 * x * y
    dist = 2 * dist

  assert x * x - d * y * y == 1, 'Incorrect solution.'
  regulator = math.log(x + y * math.sqrt(d))
  print('Regulator R: {:.3f} (estimate: {:.3f}), closest integer: {}'
        .format(regulator, dist, round(regulator)))
  print('Solution: x = {}, y = {}: {}^2 - {} * {}^2 = 1'
        .format(x, y, x, d, y))

  print(qc.stats())


if __name__ == '__main__':
  app.run(main)
