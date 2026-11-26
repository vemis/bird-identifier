"""Import this before TensorFlow to make the GPU usable on this machine (GTX 1050, TF 2.21)."""

import ctypes
import glob
import sysconfig


def preload_cusolver():
    """Work around TensorFlow 2.21 wheels missing nvidia/cusolver in their runpath.

    Without this TF cannot dlopen libcusolver.so.11, skips the GPU, and
    perch-hoplite silently falls back to the perch_v2_cpu model.
    """
    libs = glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/cusolver/lib/libcusolver.so.*")
    if libs:
        ctypes.CDLL(libs[0])


preload_cusolver()
