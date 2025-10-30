import drjit as dr
import mitsuba as mi



def cartesianToSpherical_dr(v: mi.Vector3f) -> mi.Vector2f:
    vn = dr.normalize(v)
    epsilon = 1e-6
    safe_vn_z = dr.clip(vn.z, -1.0, 1.0)
    acos = dr.acos(safe_vn_z)
    theta = acos
    atan = dr.atan2(vn.y, vn.x)
    phi = dr.select(atan < 0, atan + dr.two_pi, atan)
    return mi.Vector2f(theta / dr.pi, phi / dr.two_pi)

def warp_direction_for_sh(wo):
    return 0.5*(wo+1)

def warp_roughness_for_ob(roughness):
    return 1-dr.exp(-roughness)
