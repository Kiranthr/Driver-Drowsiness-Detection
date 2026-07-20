async function updateMetrics(){

    const response = await fetch("/metrics");

    const data = await response.json();

    document.getElementById("status").innerHTML=data.status;

    document.getElementById("ear").innerHTML=data.ear;

    document.getElementById("mar").innerHTML=data.mar;

    document.getElementById("sleepy").innerHTML=data.sleepy_eyes;

    document.getElementById("score").innerHTML=data.score+"%";

    document.getElementById("pitch").innerHTML=data.pitch;

    document.getElementById("yaw").innerHTML=data.yaw;

    document.getElementById("time").innerHTML=data.closed_time+" s";

}

setInterval(updateMetrics,500);

updateMetrics();