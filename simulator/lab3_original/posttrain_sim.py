import heapq, math
from collections import deque
from policies import accept_trajectory

def pct(vals,p):
    if not vals: return 0.0
    s=sorted(vals); return float(s[max(0,math.ceil(p/100*len(s))-1)])

def run_async(jobs, rollout_workers, trainer_workers, train_ms, update_every, max_staleness):
    # events: (time, serial, type, payload)
    events=[]; serial=0; next_job=0; current_version=0
    rollout_busy=0.0; trainer_busy=0.0; generated_tokens=0
    completed_rollouts=0; accepted=0; rejected=0
    queue=deque(); trainer_free=list(range(trainer_workers)); rollout_free=list(range(rollout_workers))
    queue_waits=[]; rollout_durations=[]; ages=[]
    accepted_since_update=0; last_time=0

    def push(t,typ,payload):
        nonlocal serial
        serial+=1; heapq.heappush(events,(t,serial,typ,payload))
    def launch_rollout(worker,t):
        nonlocal next_job, rollout_busy, generated_tokens
        if next_job>=len(jobs): return False
        j=jobs[next_job]; next_job+=1
        j2=dict(j); j2['policy_version']=current_version; j2['start_ms']=t
        rollout_busy+=j2['duration_ms']; generated_tokens+=j2['tokens']; rollout_durations.append(j2['duration_ms'])
        push(t+j2['duration_ms'],'rollout_done',(worker,j2)); return True
    def try_start_train(t):
        nonlocal rejected, trainer_busy
        while trainer_free and queue:
            ready_t,j=queue.popleft()
            age=current_version-j['policy_version']
            if not accept_trajectory(current_version,j['policy_version'],max_staleness):
                rejected+=1
                continue
            worker=trainer_free.pop()
            queue_waits.append(t-ready_t); ages.append(age); trainer_busy+=train_ms
            push(t+train_ms,'train_done',(worker,j))

    for w in rollout_free[:]:
        if launch_rollout(w,0): rollout_free.remove(w)
    while events:
        t,_,typ,payload=heapq.heappop(events); last_time=t
        if typ=='rollout_done':
            worker,j=payload; completed_rollouts+=1; queue.append((t,j)); rollout_free.append(worker)
            if launch_rollout(worker,t): rollout_free.remove(worker)
            try_start_train(t)
        elif typ=='train_done':
            worker,j=payload; accepted+=1; accepted_since_update+=1; trainer_free.append(worker)
            if accepted_since_update>=update_every:
                current_version+=1; accepted_since_update=0
            try_start_train(t)
    # Any trajectories left in queue after last trainer event need to be drained.
    t=last_time
    while queue:
        try_start_train(t)
        if not events: break
        t,_,typ,payload=heapq.heappop(events); last_time=t
        if typ=='train_done':
            worker,j=payload; accepted+=1; accepted_since_update+=1; trainer_free.append(worker)
            if accepted_since_update>=update_every:
                current_version+=1; accepted_since_update=0
    total=max(last_time,1)
    return {
      'trajectories_s':round(accepted/(total/1000),4),
      'generated_tokens_s':round(generated_tokens/(total/1000),4),
      'rollout_util':round(rollout_busy/(rollout_workers*total),4),
      'trainer_util':round(trainer_busy/(trainer_workers*total),4),
      'mean_queue_wait_ms':round(sum(queue_waits)/len(queue_waits) if queue_waits else 0,3),
      'p95_rollout_ms':round(pct(rollout_durations,95),3),
      'mean_policy_age':round(sum(ages)/len(ages) if ages else 0,4),
      'rejected_fraction':round(rejected/max(completed_rollouts,1),4)
    }

def run_sync(jobs, rollout_workers, trainer_workers, train_ms, update_every):
    # Simple barrier model: rollout batch -> wait for slowest -> train batch -> next batch.
    t=0.0; version=0; generated_tokens=0; accepted=0
    rollout_busy=0.0; trainer_busy=0.0; durs=[]; queue_waits=[]
    i=0
    while i<len(jobs):
        batch=jobs[i:i+rollout_workers]; i+=len(batch)
        if not batch: break
        maxd=max(j['duration_ms'] for j in batch)
        rollout_busy+=sum(j['duration_ms'] for j in batch); generated_tokens+=sum(j['tokens'] for j in batch); durs.extend(j['duration_ms'] for j in batch)
        t+=maxd
        # training can process trainer_workers trajectories in parallel waves
        remaining=len(batch)
        while remaining>0:
            wave=min(remaining,trainer_workers); trainer_busy+=wave*train_ms; t+=train_ms; accepted+=wave; remaining-=wave
            if accepted % update_every==0: version+=1
    total=max(t,1)
    return {
      'trajectories_s':round(accepted/(total/1000),4),
      'generated_tokens_s':round(generated_tokens/(total/1000),4),
      'rollout_util':round(rollout_busy/(rollout_workers*total),4),
      'trainer_util':round(trainer_busy/(trainer_workers*total),4),
      'mean_queue_wait_ms':0.0,
      'p95_rollout_ms':round(pct(durs,95),3),
      'mean_policy_age':0.0,
      'rejected_fraction':0.0
    }
