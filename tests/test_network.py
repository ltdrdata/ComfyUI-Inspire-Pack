import os
import socket
import subprocess
import sys
import threading
from xml.etree import ElementTree

import pytest

NAME, ADDRESS = "inspire.test", "192.0.2.1"


def datagram_socket():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def look_up_in_a_thread():
    thread = threading.Thread(target=socket.getaddrinfo, args=(NAME, 443))
    thread.start()
    thread.join()


def look_up_and_catch_the_refusal():
    try:
        socket.getaddrinfo(NAME, 443)
    except BaseException:
        pass


def connect_to_a_unix_socket():
    with pytest.raises(FileNotFoundError):
        socket.socket(socket.AF_UNIX).connect("/no/such/socket")


REFUSED = {
    "getaddrinfo": (NAME, lambda: socket.getaddrinfo(NAME, 443)),
    "gethostbyname": (NAME, lambda: socket.gethostbyname(NAME)),
    "gethostbyaddr": (ADDRESS, lambda: socket.gethostbyaddr(ADDRESS)),
    "getnameinfo": (ADDRESS, lambda: socket.getnameinfo((ADDRESS, 443), 0)),
    "connect": (ADDRESS, lambda: datagram_socket().connect((ADDRESS, 443))),
    "sendto": (ADDRESS, lambda: datagram_socket().sendto(b"", (ADDRESS, 443))),
}
REFUSED_OUT_OF_SIGHT = {"in a thread": look_up_in_a_thread, "under except BaseException": look_up_and_catch_the_refusal}
PASSED = {
    "localhost": lambda: socket.getaddrinfo("localhost", 443),
    "LOCALHOST": lambda: socket.getaddrinfo("LOCALHOST", 443),
    "127.0.0.1": lambda: datagram_socket().connect(("127.0.0.1", 443)),
    "127.0.0.1 as bytes": lambda: datagram_socket().connect((b"127.0.0.1", 443)),
    "::1": lambda: socket.getaddrinfo("::1", 443),
}
# Python has no sendmsg() and no Unix sockets on Windows
if sys.platform != "win32":
    REFUSED["sendmsg"] = (ADDRESS, lambda: datagram_socket().sendmsg([b""], [], 0, (ADDRESS, 443)))
    PASSED["a Unix socket"] = connect_to_a_unix_socket

ATTEMPTS = {name: reach for name, (_, reach) in REFUSED.items()} | REFUSED_OUT_OF_SIGHT | PASSED


@pytest.mark.parametrize("name", ATTEMPTS)
def attempt(name, record_property):
    ATTEMPTS[name]()
    record_property("came back", True)


@pytest.fixture
def looks_up_when_it_ends():
    yield
    look_up_and_catch_the_refusal()


def attempt_in_a_teardown(looks_up_when_it_ends):
    pass


@pytest.fixture(scope="module")
def reports(tmp_path_factory):
    file = tmp_path_factory.mktemp("network") / "report.xml"
    # python_functions: pytest collects the functions whose name starts with it. PYTEST_ADDOPTS: pytest takes more options from it
    env = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "python_functions=attempt", f"--junitxml={file}", __file__], env=env)
    return {case.get("name"): {part.tag: part.get("message") for part in case} for case in ElementTree.parse(file).iter("testcase")}


@pytest.mark.parametrize("name", REFUSED)
def test_a_call_that_reaches_for_another_machine_is_stopped_and_fails_the_test_with_the_name_of_that_machine(reports, name):
    host, _ = REFUSED[name]
    report = reports[f"attempt[{name}]"]
    assert report.keys() == {"failure"}
    assert f"tried to reach {host}." in report["failure"]


@pytest.mark.parametrize("name", REFUSED_OUT_OF_SIGHT)
def test_a_refusal_that_does_not_reach_the_test_fails_it_too(reports, name):
    report = reports[f"attempt[{name}]"]
    assert report.keys() == {"properties", "failure"}
    assert f"tried to reach {NAME}." in report["failure"]


def test_a_refusal_in_the_teardown_of_a_fixture_fails_the_test_that_used_it(reports):
    assert f"tried to reach {NAME}." in reports["attempt_in_a_teardown"]["error"]


@pytest.mark.parametrize("name", PASSED)
def test_a_test_that_reaches_for_this_machine_passes(reports, name):
    assert reports[f"attempt[{name}]"].keys() == {"properties"}
