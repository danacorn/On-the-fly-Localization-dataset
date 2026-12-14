"""The same trajectory renderer for saved plots, animated GIFs and notebook previews."""
import numpy as np


def trajectory_figure(record, options, *, until=None, threshold=None):
    """Draw active array-local directions over time. 'until' is an inclusive frame index."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2,1,sharex=True,figsize=(9,5),layout='constrained')
    draw_trajectory(axes, record, options, until=until, threshold=threshold)
    return fig


def draw_trajectory(axes, record, options, *, until=None, threshold=None):
    time = record['time_s']
    stop = len(time) if until is None else min(len(time), max(1, int(until)+1))
    pred_threshold = float(record['threshold']) if threshold is None else threshold
    for axis, component, ylabel, limits in zip(axes,(1,0),('Azimuth (deg)','Colatitude (deg)'),
                                                ('azimuth_limits','colatitude_limits')):
        axis.clear()
        for name, symbol, cutoff in [('gt','x',float(record['gt_threshold'])),('pred','o',pred_threshold)]:
            scores = record[name+'_activity'][:stop]
            angles = np.rad2deg(record[name+'_doa'][:stop,:,component])
            if component == 1:
                angles = (angles+180)%360-180
            for slot in range(scores.shape[-1]):
                active = scores[:,slot] > np.float32(cutoff)
                if options['show_inactive']:
                    axis.scatter(time[:stop][~active],angles[~active,slot],s=options['point_size'],
                                 marker=symbol,alpha=.12,color=f'C{slot%10}')
                axis.scatter(time[:stop][active],angles[active,slot],s=options['point_size'],
                             marker=symbol,alpha=.85,color=f'C{slot%10}',
                             label=f'{name} {slot+1}')
        axis.set_ylabel(ylabel)
        axis.set_ylim(*options[limits])
        axis.set_xlim(time[0]-.01,time[-1]+.01)
        axis.grid(alpha=.2)
    axes[0].legend(ncol=4,fontsize='small',loc='upper left')
    axes[1].set_xlabel('Recording time (s)')


def save_visualizations(record, options, path, best_checkpoint):
    import matplotlib.pyplot as plt
    if options['plots']:
        fig = trajectory_figure(record,options)
        fig.savefig(path.with_suffix('.png'), dpi=options['dpi'])
        plt.close(fig)
    if options['gif'] and best_checkpoint:
        from matplotlib.animation import FuncAnimation, PillowWriter
        fig, axes = plt.subplots(2,1,sharex=True,figsize=(9,5),layout='constrained')
        last = len(record['time_s'])-1
        frames = list(range(0,last+1,options['frame_stride']))
        if frames[-1] != last:
            frames.append(last)
        anim = FuncAnimation(fig,lambda i:draw_trajectory(axes,record,options,until=i),
                             frames=frames,interval=1000/options['fps'],cache_frame_data=False)
        anim.save(path.with_suffix('.gif'),writer=PillowWriter(fps=options['fps']),dpi=options['dpi'])
        plt.close(fig)
