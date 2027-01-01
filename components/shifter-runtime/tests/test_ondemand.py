"""Memory of a component that is used now and then: lent to caches while it is closed, back before it opens."""
from concurrent.futures import Future
import queue
import threading
import time

import pytest

from test_cache_arbitration import LIMIT, MIB, FakeProgram

from shifter.recipes.types.memory.cache_arbitration import CacheArbitration, CacheLoans
from shifter.runtime.arbitration import ResizeFailed
from shifter.runtime.memory import Claim, MemoryLimitError, MemoryManager
from shifter.runtime.ondemand import AGAIN, OnDemandComponent, OnDemandGrant

SIZE = 900 * MIB


class Program(FakeProgram):
    """A program whose limits a loan can raise."""

    def __init__(self, **options):
        super().__init__(**options)
        self.limit, self.filled, self.kept = LIMIT, True, 0
        self.cache_bytes = 8000 * MIB

    @property
    def free(self):
        return self.limit - self.other - self.cache_bytes - self.history_cache_bytes

    def extend(self, size):
        assert size > 0 or self.free >= -size, "memory left before it was free"
        self.limit += size

    def sample_cache_regions(self, tokens):
        sample = super().sample_cache_regions(tokens)
        sample["experts"]["minimum"] = max(sample["experts"]["minimum"], self.kept)
        return sample


class Owner:
    """The thread that runs the models: tasks run between its steps."""

    def __init__(self):
        self.tasks, self.stepping = queue.Queue(), threading.Lock()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def between_steps(self, task):
        future = Future()
        self.tasks.put((task, future))
        return future

    def run(self):
        while (item := self.tasks.get()) is not None:
            task, future = item
            with self.stepping:
                try:
                    result = task()
                except BaseException as error:
                    future.set_exception(error)
                    continue
            if result is AGAIN:
                time.sleep(.002)
                self.tasks.put(item)
            else:
                future.set_result(result)

    def settle(self):
        self.between_steps(lambda: None).result(5)

    def close(self):
        self.tasks.put(None)
        self.thread.join()


@pytest.fixture
def owner():
    owner = Owner()
    yield owner
    owner.close()


def caches(program, account=None):
    arbitration = CacheArbitration(program, LIMIT, 0, program.extend, account)
    arbitration.round(100, "admission")
    return arbitration, CacheLoans(lambda: arbitration, threading.RLock)


class Part:
    def __init__(self, fail=None):
        self.closed, self.fail = False, fail

    def close(self):
        if self.fail:
            raise self.fail
        self.closed = True


def card(program):
    """The engine's side: one account that counts everything the program holds."""
    engine = MemoryManager(0, {"sycl:x": LIMIT})
    account, = engine.reserve([Claim("engine", "native ledger", "sycl:x", LIMIT)])
    account.minimum = 0
    account.bind(lambda: program.limit - program.free)
    return engine, account


def held(program):
    return program.cache_bytes + program.history_cache_bytes


def test_a_loan_grows_the_caches_and_comes_back_whole(owner):
    program = Program()
    arbitration, loans = caches(program)
    before, others = held(program), program.free
    grant = OnDemandGrant("part", SIZE, 64 * MIB)
    grant.connect([loans], owner.between_steps)
    owner.settle()
    assert grant.lent == held(program) - before and 700 * MIB < grant.lent <= SIZE - 64 * MIB
    assert program.free == others                       # everything else on the card has the room it had
    for _ in range(3):
        grant.acquire()
        assert grant.lent == 0 and held(program) <= before and program.limit == LIMIT
        assert arbitration.memory.pool("device").limit == LIMIT and not arbitration.record()["disagreements"]
        grant.release()
        owner.settle()
        assert grant.lent > 700 * MIB
    assert grant.record()["recalls"] == 3


def test_required_memory_never_takes_what_was_borrowed(owner):
    program = Program()
    arbitration, loans = caches(program)
    grant = OnDemandGrant("part", SIZE)
    grant.connect([loans], owner.between_steps)
    owner.settle()
    # A cache that can give up little beyond the loan, and other memory that wants more.
    program.kept = program.cache_bytes - grant.lent - 32 * MIB
    program.headroom += 600 * MIB
    arbitration.round(100, "decode")
    assert arbitration.refused == 1
    grant.acquire()
    assert grant.lent == 0 and program.limit == LIMIT


def test_two_stages_on_one_card_share_a_loan_and_each_pays_it_back(owner):
    programs = [Program(), Program()]
    borrowers = [caches(program)[1] for program in programs]
    grant = OnDemandGrant("part", SIZE)
    grant.connect(borrowers, owner.between_steps)
    owner.settle()
    assert all(program.limit - LIMIT >= 400 * MIB for program in programs)
    assert sum(program.limit - LIMIT for program in programs) == grant.lent <= SIZE
    grant.acquire()
    assert [program.limit for program in programs] == [LIMIT, LIMIT]


def test_two_components_borrowing_out_to_one_cache_recall_only_their_own(owner):
    program = Program()
    _, loans = caches(program)
    first, second = OnDemandGrant("a", SIZE), OnDemandGrant("b", SIZE)
    for grant in (first, second):
        grant.connect([loans], owner.between_steps)
    owner.settle()
    assert program.limit - LIMIT == first.lent + second.lent > SIZE
    first.acquire()
    assert first.lent == 0 and program.limit - LIMIT == second.lent > 0


def test_the_engines_ledger_counts_a_loan_once(owner):
    program = Program()
    engine, account = card(program)
    _, loans = caches(program, account)
    grant = OnDemandGrant("part", SIZE)
    grant.connect([loans], owner.between_steps)
    owner.settle()
    assert engine.pool("sycl:x").limit == LIMIT + grant.lent and not engine.reconcile()
    grant.acquire()
    assert engine.pool("sycl:x").limit == LIMIT and not engine.reconcile()


def test_nothing_is_lent_without_a_cache_that_can_return_it(owner):
    sealed = Program(sealed=True)
    grant = OnDemandGrant("part", SIZE)
    grant.connect([caches(sealed)[1]], owner.between_steps)
    owner.settle()
    grant.acquire()
    assert sealed.limit == LIMIT and grant.record()["peak_lent_bytes"] <= SIZE
    alone = OnDemandGrant("part", SIZE)                 # a card without a model
    alone.connect([], owner.between_steps, ["why"])
    alone.acquire()
    alone.release()
    assert alone.record()["lent_bytes"] == 0 and alone.record()["limits"] == ["why"]


def test_lending_waits_until_the_caches_exist(owner):
    program = Program()
    program.filled = False
    _, loans = caches(program)
    grant = OnDemandGrant("part", SIZE)
    grant.connect([loans], owner.between_steps)
    time.sleep(.02)
    assert grant.lent == 0
    program.filled = True
    for _ in range(100):
        if grant.lent:
            break
        time.sleep(.01)
    assert grant.lent > 0


def test_a_refused_or_partial_recall_keeps_what_is_owed_charged(owner):
    program = Program()
    _, loans = caches(program)
    grant = OnDemandGrant("part", SIZE)
    grant.connect([loans], owner.between_steps)
    owner.settle()
    lent, program.kept = grant.lent, program.cache_bytes
    with pytest.raises(MemoryLimitError):
        grant.acquire()
    assert 0 < grant.lent <= lent and program.limit - LIMIT == grant.lent and not grant.held
    program.kept = 0
    program.broken = "cache_bytes"                      # the driver refuses once, and nothing changed
    with pytest.raises(MemoryLimitError):
        grant.acquire()
    program.broken = None
    grant.acquire()
    assert grant.lent == 0 and program.limit == LIMIT


def test_a_resize_that_breaks_a_cache_is_never_forgotten(owner):
    program = Program()
    program.error = RuntimeError("the device was lost")
    _, loans = caches(program)
    program.broken = "cache_bytes"
    grant = OnDemandGrant("part", SIZE)
    grant.connect([loans], owner.between_steps)
    owner.settle()
    assert grant.lent == SIZE                           # unknown, so all of it
    with pytest.raises(RuntimeError):
        grant.acquire()


def component(owner, idle=.05, **options):
    program, parts = Program(), []
    arbitration, loans = caches(program)

    def opened():
        assert program.limit == LIMIT, "opened before its memory came back"
        parts.append(Part())
        return parts[-1]
    grant = OnDemandGrant("part", SIZE)
    made = OnDemandComponent(options.pop("opened", opened), grant=grant, idle_timeout=idle, **options)
    made.connect([loans], owner.between_steps)
    owner.settle()
    return made, program, parts


def wait_for(condition):
    limit = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < limit
        time.sleep(.002)


def test_the_component_opens_on_use_and_closes_when_idle(owner):
    made, program, parts = component(owner)
    assert not parts and program.limit > LIMIT
    with made.use() as part:
        assert part is parts[0] and program.limit == LIMIT
        time.sleep(.1)
        assert not part.closed                          # in use for longer than the timeout
    with made.use() as again:
        assert again is part
    wait_for(lambda: part.closed and program.limit > LIMIT)
    with made.use() as fresh:
        assert fresh is not part
    assert made.statistics["loads"] == 2
    made.close()
    assert fresh.closed


def test_zero_closes_after_the_last_user_and_interest_keeps_it(owner):
    made, program, parts = component(owner, 0)
    with made.interest():
        for _ in range(3):
            with made.use():
                pass
            time.sleep(.01)
        assert len(parts) == 1 and not parts[0].closed
    wait_for(lambda: parts[0].closed)
    made.close()


def test_users_at_once_open_it_once_and_a_user_during_teardown_reopens_it(owner):
    made, program, parts = component(owner, 30)
    seen = []

    def use():
        with made.use() as part:
            seen.append(part)
    threads = [threading.Thread(target=use) for _ in range(8)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert len(parts) == 1 and len(seen) == 8
    slow, closing = parts[0].close, threading.Event()

    def close():
        closing.set()
        time.sleep(.05)
        slow()
    parts[0].close = close
    made.idle_timeout = 0
    made._idle_from_now()
    assert closing.wait(5)
    use()                                               # arrives while the first one is closing
    assert parts[0].closed and seen[-1] is parts[1]
    made.close()


def test_a_cancelled_waiter_returns_the_memory_and_closes_nothing_of_others(owner):
    made, program, parts = component(owner, 30)

    def gone():
        if made.grant.held:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        with made.use(gone):
            pass
    owner.settle()
    assert not parts and program.limit > LIMIT
    with made.use() as part:
        waiter = threading.Thread(target=lambda: pytest.raises(InterruptedError, made.use(gone).__enter__))
        waiter.start()
        time.sleep(.01)
        assert not part.closed
    waiter.join()
    assert made.current is part and not part.closed
    made.close()


def test_failures_return_the_memory_and_the_next_use_starts_over(owner):
    made, program, parts = component(owner, 30)
    with pytest.raises(ZeroDivisionError):
        with made.use():
            1 / 0
    owner.settle()
    assert parts[0].closed and program.limit > LIMIT
    opener, made._open = made._open, lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        with made.use():
            pass
    owner.settle()
    assert program.limit > LIMIT and not made.grant.held
    made._open = opener
    with made.use() as part:
        part.fail = RuntimeError("stuck")
        assert program.limit == LIMIT
    made.idle_timeout = 0
    made._idle_from_now()
    wait_for(lambda: made.grant.uncertain)
    owner.settle()
    assert program.limit == LIMIT                       # it may still hold its memory: nothing is lent again
    part.fail = None
    made.close()


def test_a_running_step_is_waited_for(owner):
    made, program, parts = component(owner, 30)
    order = []

    def use():
        with made.use():
            order.append("used")
    with owner.stepping:
        user = threading.Thread(target=use)
        user.start()
        time.sleep(.05)
        assert not parts and program.limit > LIMIT
        order.append("stepped")
    user.join()
    assert order == ["stepped", "used"]
    made.close()


def test_without_a_timeout_it_stays(owner):
    parts = []
    made = OnDemandComponent(lambda: parts.append(Part()) or parts[-1], eager=True)
    made.connect([], owner.between_steps)
    with made.use() as part:
        pass
    assert part is parts[0] and not part.closed and made._thread is None
    made.close()
    with pytest.raises(RuntimeError, match="closed"):
        with made.use():
            pass
    assert part.closed


@pytest.mark.parametrize("graceful", [False, True])
def test_a_component_that_was_not_released_never_opens_a_second_time(owner, graceful):
    """Destruction fails while idle, or after a failed use. Its memory stays charged, the models go on, and only a close that
    succeeds makes it usable again."""
    made, program, parts = component(owner, 30)
    with pytest.raises(ZeroDivisionError) if not graceful else pytest.MonkeyPatch.context() as caught:
        with made.use() as part:
            part.fail = RuntimeError("the driver refused")
            if not graceful:
                1 / 0
    if graceful:
        made.idle_timeout = 0
        made._idle_from_now()
        wait_for(lambda: made.grant.uncertain)
        made.idle_timeout = 30
    else:                                               # the first error is the one reported
        assert "the driver refused" in caught.value.__notes__[0]
    for _ in range(2):
        with pytest.raises(MemoryLimitError, match="was not released"):
            with made.use():
                pass
    with pytest.raises(MemoryLimitError):
        made.grant.acquire()
    made.grant.release()
    owner.settle()
    assert len(parts) == 1 and made.current is None and made.statistics["loads"] == 1
    assert made.grant.held and made.grant.lent == 0 and program.limit == LIMIT
    program.headroom += 64 * MIB                        # the model beside it still runs and rebalances
    assert owner.between_steps(lambda: program.free >= 0).result(5)
    part.fail = None
    with made.use() as fresh:
        assert part.closed and fresh is parts[1] and not made.grant.uncertain
    made.idle_timeout = 0
    made._idle_from_now()
    wait_for(lambda: program.limit > LIMIT)
    made.close()


def test_a_server_that_closes_tries_once_more_and_reports_what_stays():
    made = OnDemandComponent(lambda: Part(RuntimeError("stuck")))
    with made.use() as part:
        pass
    with pytest.raises(MemoryLimitError, match="was not released"):
        made.close()
    part.fail = None
    made.close()
    assert part.closed


FAULTS = ("account", "native refuses", "native fails", "undo fails")


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize("repaying", [False, True])
def test_a_failed_change_of_limits_leaves_every_ledger_equal_or_quarantined(owner, fault, repaying, monkeypatch):
    program = Program()
    engine, account = card(program)
    arbitration, loans = caches(program, account)
    grant = OnDemandGrant("part", SIZE)
    extend, native, broken = account.extend, program.extend, [not repaying]
    arbitration._extend = lambda size: change(size)

    def book(size):
        book.calls += 1
        if broken[0] and (fault == "account" or fault == "undo fails" and book.calls % 2 == 0):
            raise MemoryLimitError("account") if fault == "account" else RuntimeError("the undo failed")
        extend(size)

    def change(size):
        if broken[0] and fault != "account":
            raise RuntimeError("lost") if fault == "native fails" else MemoryLimitError("refused")
        native(size)
    book.calls = 0
    monkeypatch.setattr(account, "extend", book)
    equal = lambda: (program.limit == arbitration.memory.pool("device").limit == engine.pool("sycl:x").limit  # noqa: E731
                     and not engine.reconcile() and not arbitration.memory.reconcile())
    grant.connect([loans], owner.between_steps)
    owner.settle()
    quarantined = fault in ("native fails", "undo fails")
    if repaying:
        lent = grant.lent
        assert lent and equal()
        broken[0], book.calls = True, 0
        with pytest.raises(MemoryLimitError if not quarantined else ResizeFailed):
            grant.acquire()
        assert grant.lent == lent == program.limit - LIMIT      # nothing was returned, so all of it stays charged
        assert arbitration.loans == {grant: lent}
    elif quarantined:
        assert grant.lent == SIZE                               # unknown, so all of it
    else:
        assert grant.lent == 0 and program.limit == LIMIT and not arbitration.loans
    if quarantined:
        assert arbitration.arbiter.broken is not None
        broken[0] = False
        for step in (grant.acquire, lambda: arbitration.round(100, "decode")):
            with pytest.raises(ResizeFailed):
                step()
        assert grant.lent
        return
    assert equal()
    broken[0] = False                                           # a refusal passes: the next attempt works
    grant.acquire()
    assert grant.lent == 0 and program.limit == LIMIT and equal()
    grant.release()
    owner.settle()
    assert grant.lent and equal()


def test_a_grant_offers_what_its_policy_says(owner):
    programs = [Program(), Program()]
    borrowers = [caches(program)[1] for program in programs]
    grant = OnDemandGrant("part", SIZE, share=lambda room, left: room)          # all of it to the first
    grant.connect(borrowers, owner.between_steps)
    owner.settle()
    assert programs[0].limit - LIMIT > 800 * MIB and programs[1].limit - LIMIT <= SIZE - (programs[0].limit - LIMIT)
    grant.acquire()
    assert [program.limit for program in programs] == [LIMIT, LIMIT]
