# -*- coding: utf-8 -*-
"""
Tisapph_set_wavelength

Tune the Ti:sapph to one wavelength and do nothing else. No reset_cfm: the
AOM, the plate, the PM100D (its wavelength setting too) and the photodiode
stay as they are, and there's no wait for the laser to settle afterwards.

FROM THE CONTROL PANEL
----------------------
    import majorroutines.calibration.Tisapph_set_wavelength as ti_wl
    ti_wl.set_tisapph_wavelength(712.0)
"""

import utils.tool_belt as tb


def set_tisapph_wavelength(wavelength_nm):
    """Tune the Ti:sapph to wavelength_nm (in nm). Nothing else."""
    wavelength_nm = float(wavelength_nm)
    tb.get_server_tisapph().set_wavelength_nm(wavelength_nm)
    print(f"Ti:sapph set to {wavelength_nm:g} nm")


if __name__ == "__main__":
    set_tisapph_wavelength(696.30)  # the wavelength to set, in nm