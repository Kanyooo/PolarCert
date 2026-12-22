"""PolarCert: normwise storage-error bounds for polynomial polar iterations."""
from .interval import SCHEMES, Certificate, Selection, certify_interval, select_precision, witnesses
from .spectral import (QUINTIC, JointBounds, SpectrumCertificate, block,
                       certify_spectrum, joint_error, propagation)
__version__ = '0.1.0'
__all__ = ['SCHEMES','QUINTIC','Certificate','Selection','JointBounds','SpectrumCertificate',
           'block','propagation','joint_error','certify_spectrum','certify_interval',
           'select_precision','witnesses']
