"""Bounded smooth paths and rigid-array poses without per-knot white noise."""
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

BENCHMARK2 = np.array([
    [-.028,.030,-.040],[.006,.057,0],[.022,.022,-.046],[-.055,-.024,-.025],
    [-.031,.023,.042],[-.032,.011,.046],[-.025,-.003,.051],[-.036,-.027,.038],
    [-.035,-.043,.025],[.029,-.048,-.012],[.034,-.030,.037],[.035,.025,.039]],dtype=np.float32)


def _path(rng, lower, upper, times, max_speed, kind='bezier', static=False):
    """Convex/bounded analytic paths; derivative bound guarantees speed limit."""
    start = rng.uniform(lower, upper)
    if len(times)==1 or static or max_speed==0:
        return np.broadcast_to(start,(len(times),3)).copy()
    duration = times[-1]-times[0]
    u = (times-times[0])/duration
    if kind == 'linear':
        delta = rng.uniform(lower,upper)-start
        delta *= min(1.,max_speed*duration/max(np.linalg.norm(delta),1e-12))
        return start+u[:,None]*delta
    if kind == 'bezier':
        control = np.vstack([start,rng.uniform(lower,upper,(3,3))])
        # Cubic derivative is a convex combination of 3*(Pi+1-Pi).
        bound=3*np.linalg.norm(np.diff(control,axis=0),axis=1).max()/duration
        control=start+(control-start)*min(1.,max_speed/max(bound,1e-12))
        v=u[:,None]
        return (1-v)**3*control[0]+3*(1-v)**2*v*control[1]+3*(1-v)*v**2*control[2]+v**3*control[3]
    if kind=='sinusoid':
        center=rng.uniform(lower,upper)
        amplitude=np.minimum(center-lower,upper-center)*rng.uniform(.1,.8,3)
        frequency=rng.uniform(.25,1.5,3)/duration
        bound=np.linalg.norm(amplitude*2*np.pi*frequency)
        amplitude*=min(1.,max_speed/max(bound,1e-12))
        phase=rng.uniform(-np.pi,np.pi,3)
        return center+amplitude*np.sin(2*np.pi*times[:,None]*frequency+phase)
    raise ValueError(f'Unknown path kind {kind}')


def segment_min_distance(a,b):
    """Minimum distance over piecewise linear relative motion, including interiors."""
    d=np.asarray(a)-np.asarray(b)
    if len(d)==1:
        return np.linalg.norm(d[0])
    v=np.diff(d,axis=0)
    u=np.clip(-np.sum(d[:-1]*v,axis=1)/np.maximum(np.sum(v*v,axis=1),1e-20),0,1)
    return np.linalg.norm(d[:-1]+u[:,None]*v,axis=1).min()


def make_trajectories(rng, config, local_mics, room, source_count, noise_count=1):
    """Sample smooth 3-D paths, preserving the scene RNG used for speech and noise."""
    profile = config.trajectory_height_profile
    if profile is None or profile['probability'] == 0:
        return _draw_trajectories(rng, config, local_mics, room, source_count, noise_count, None)

    paired = deepcopy(rng)
    if profile['probability'] < 1:
        # A separate stream makes the mixture decision independent of the path type.
        seed = int(deepcopy(paired).bit_generator.random_raw())
        selected = np.random.default_rng([seed, 491]).random() < profile['probability']
        if not selected:
            geometry = _draw_trajectories(rng, config, local_mics, room, source_count, noise_count, None)
            geometry['trajectory_height_profile_applied'] = False
            return geometry

    # A changed height can cause a different number of separation retries. Advance the
    # caller's RNG exactly as the original path would, so later audio draws still pair.
    try:
        _draw_trajectories(rng, config, local_mics, room, source_count, noise_count, None)
    except (ValueError, RuntimeError):
        # A valid absolute z band can rescue a room whose original placement failed.
        # There is no original audio stream to pair with in that case.
        rng.bit_generator.state = paired.bit_generator.state
        paired = rng
    geometry = _draw_trajectories(paired, config, local_mics, room, source_count, noise_count, profile)
    geometry['trajectory_height_profile_applied'] = True
    return geometry


def _draw_trajectories(rng, config, local_mics, room, source_count, noise_count, profile):
    k=config.resolved_trajectory_points
    times=np.linspace(0,config.duration,k,dtype=np.float64) if k>1 else np.zeros(1)
    radius=np.linalg.norm(local_mics,axis=1).max()
    lo=np.maximum(config.wall_margin+radius,np.asarray(config.array_pos_min)*room)
    hi=np.minimum(room-config.wall_margin-radius,np.asarray(config.array_pos_max)*room)
    speech_lo = np.full(3, config.wall_margin, dtype=np.float64)
    speech_hi = room - config.wall_margin
    if profile is not None:
        speech_hi = np.asarray(speech_hi, dtype=np.float64)
        array_range = profile['array_center_z_m']
        lo[2] = max(config.wall_margin + radius, array_range[0])
        hi[2] = min(room[2] - config.wall_margin - radius, array_range[1])
        speech_lo[2] = max(config.wall_margin, profile['speech_z_m'][0])
        speech_hi[2] = min(room[2] - config.wall_margin, profile['speech_z_m'][1])
        if lo[2] > hi[2] or speech_lo[2] > speech_hi[2]:
            raise ValueError('trajectory_height_profile has no usable height in this room after wall/array clearance')
    if np.any(lo[:2] >= hi[:2]) or (profile is None and lo[2] >= hi[2]):
        raise ValueError('Array topology does not fit the configured room/position range')
    center=_path(rng,lo,hi,times,config.array_max_speed,kind=str(rng.choice(config.trajectory_types)),static=not config.array_moving)
    if profile is not None:
        # A Bezier sum of constant controls can miss an exact height by an ulp.
        np.clip(center[:, 2], lo[2], hi[2], out=center[:, 2])
    init=np.array([rng.uniform(-15,15),rng.uniform(-15,15),rng.uniform(-180,180)]) if config.random_initial_orientation else np.zeros(3)
    axis=rng.normal(size=3);axis/=max(np.linalg.norm(axis),1e-12)
    # Fixed-axis incremental rotation gives an exact angular velocity bound.
    omega=np.deg2rad(rng.uniform(-config.array_max_rotation_deg_s,config.array_max_rotation_deg_s)) if config.array_rotating else 0.
    rotations=(Rotation.from_rotvec(times[:,None]*axis*omega)*Rotation.from_euler('xyz',init,degrees=True)).as_matrix()
    mics=center[:,None,:]+np.einsum('kij,mj->kmi',rotations,local_mics)
    source_list=[]; kinds=[]
    for s in range(source_count+noise_count):
        lower = speech_lo if s < source_count else np.full(3, config.wall_margin)
        upper = speech_hi if s < source_count else room - config.wall_margin
        for attempt in range(256):
            static=config.source_state=='static' or rng.random()<config.static_probability
            kind=str(rng.choice(config.trajectory_types))
            candidate=_path(rng,lower,upper,times,config.source_max_speed,kind,static)
            if profile is not None and s < source_count:
                np.clip(candidate[:, 2], lower[2], upper[2], out=candidate[:, 2])
            # Radius accounts for rotating receiver offsets between knots.
            if segment_min_distance(candidate,center)<config.min_source_array_distance+radius:
                continue
            if any(segment_min_distance(candidate,prev)<config.min_source_source_distance for prev in source_list):
                continue
            source_list.append(candidate); kinds.append('static' if static else kind)
            break
        else:
            raise RuntimeError('Could not fit source trajectories; relax separation or enlarge room')
    positions=np.stack(source_list,axis=1)
    return dict(timestamps=times,source_positions=positions[:,:source_count],noise_positions=positions[:,source_count:],
                array_centers=center,rotations=rotations,mic_positions=mics,trajectory_kinds=kinds)


def interpolate_positions(times,values,query):
    values=np.asarray(values)
    flat=values.reshape(len(times),-1)
    out=np.column_stack([np.interp(query,times,flat[:,j]) for j in range(flat.shape[1])])
    return out.reshape((len(query),)+values.shape[1:])


def resample_geometry(geometry, *, rir_rate_hz=None, trajectory_points=None, duration=None):
    """Resample one prepared scene without drawing another trajectory.

    Exactly one rate or point count is required. Translation/source positions
    follow the existing piecewise-linear path; rotations use SLERP and microphone
    positions are rebuilt from the rigid local topology. For matched A/B tests,
    prepare one sufficiently dense scene, then call this helper for each rate.
    Changing DatasetConfig's rate and preparing again may change rejection
    sampling decisions, so equal seeds alone do not guarantee matched geometry.
    """
    import math
    from numbers import Integral, Real
    if (rir_rate_hz is None) == (trajectory_points is None):
        raise ValueError('provide exactly one of rir_rate_hz or trajectory_points')
    times = np.asarray(geometry['timestamps'], dtype=np.float64)
    if times.ndim != 1 or len(times) == 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('geometry timestamps must be finite and strictly increasing')
    if abs(times[0]) > 1e-10:
        raise ValueError('geometry must start at zero')
    total = float(times[-1]) if duration is None else float(duration)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('positive duration is required (explicitly for one-knot geometry)')
    if len(times) > 1 and not np.isclose(total, times[-1], rtol=0, atol=1e-9):
        raise ValueError('duration must match the existing path endpoint')
    if rir_rate_hz is not None:
        if isinstance(rir_rate_hz, bool) or not isinstance(rir_rate_hz, Real) or not np.isfinite(rir_rate_hz) or rir_rate_hz <= 0:
            raise ValueError('rir_rate_hz must be finite and positive')
        count = math.ceil(total * rir_rate_hz) + 1
    else:
        if isinstance(trajectory_points, bool) or not isinstance(trajectory_points, Integral) or trajectory_points < 1:
            raise ValueError('trajectory_points must be a positive integer')
        count = int(trajectory_points)
    query = np.linspace(0, total, count) if count > 1 else np.zeros(1)
    result = dict(geometry)
    for key in ('source_positions', 'noise_positions', 'array_centers'):
        values = np.asarray(geometry[key])
        if values.shape[0] != len(times) or not np.isfinite(values).all():
            raise ValueError(f'invalid {key} geometry')
        result[key] = interpolate_positions(times, values, query)
    rotation = np.asarray(geometry['rotations'], dtype=np.float64)
    microphone = np.asarray(geometry['mic_positions'], dtype=np.float64)
    if rotation.shape != (len(times), 3, 3) or microphone.shape[0] != len(times) or microphone.shape[-1] != 3:
        raise ValueError('invalid rigid-array geometry shapes')
    if not np.isfinite(rotation).all() or not np.isfinite(microphone).all():
        raise ValueError('rigid-array geometry must be finite')
    local = (microphone[0] - np.asarray(geometry['array_centers'])[0]) @ rotation[0]
    result['rotations'] = (Slerp(times, Rotation.from_matrix(rotation))(query).as_matrix()
                           if len(times) > 1 else np.broadcast_to(rotation[0], (count, 3, 3)).copy())
    result['mic_positions'] = result['array_centers'][:, None, :] + np.einsum('kij,mj->kmi', result['rotations'], local)
    result['timestamps'] = query
    return result


def receiver_labels(geometry,source_positions,source_vad,fs,c=343.):
    """Arrival-aligned geometric local DOA and occupancy on the receiver grid.

    Uses the same frozen-pose emission knots as dynamic RIRs. Slerp keeps array
    orientation rigid while receiver timestamps include centre propagation delay.
    """
    times=geometry['timestamps'];n=len(source_vad);samples=np.arange(n)/fs
    source_count=source_positions.shape[1]
    doa=np.zeros((n,2,source_count),np.float32);vad=np.zeros((n,source_count),np.float32)
    rotations=geometry['rotations']
    for s in range(source_count):
        relative=source_positions[:,s]-geometry['array_centers']
        distance=np.linalg.norm(relative,axis=-1)
        arrival=times+distance/c
        # Physical speed limits ensure monotonic arrival times.
        if len(arrival)>1 and np.any(np.diff(arrival)<=0):
            raise ValueError('Non-monotonic receiver times; source speed must remain subsonic')
        local=np.einsum('kji,kj->ki',rotations,relative)
        unit=local/np.maximum(distance[:,None],1e-12)
        interpolated=interpolate_positions(arrival,unit,samples)
        doa[:,0,s]=np.arctan2(np.linalg.norm(interpolated[:,:2],axis=-1),interpolated[:,2])
        doa[:,1,s]=np.arctan2(interpolated[:,1],interpolated[:,0])
        delay=np.interp(samples,arrival,distance/c)
        emission=samples-delay
        vad[:,s]=np.interp(emission,samples,source_vad[:,s],left=0,right=0)
    return doa,vad


def segment_labels(doa,vad,length,step,max_sources):
    starts=np.arange(0,len(doa)-length+1,step)
    out_doa=np.zeros((len(starts),2,max_sources),np.float32)
    out_vad=np.zeros((len(starts),max_sources),np.float32)
    s=doa.shape[-1]
    # Unwrap only within each short window, matching the old label convention.
    for i,start in enumerate(starts):
        window=doa[start:start+length]
        out_doa[i,0,:s]=window[:,0].mean(0)
        out_doa[i,1,:s]=(np.unwrap(window[:,1],axis=0).mean(0)+np.pi)%(2*np.pi)-np.pi
        out_vad[i,:s]=vad[start:start+length].mean(0)
    return out_doa,out_vad
