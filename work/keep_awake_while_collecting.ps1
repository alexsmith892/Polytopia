param(
    [Parameter(Mandatory = $true)]
    [int]$MonitoredPid
)

Add-Type @"
using System.Runtime.InteropServices;

public static class CollectionPowerRequest
{
    [DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
}
"@

$continuous = [Convert]::ToUInt32("80000000", 16)
$systemRequired = [uint32]0x00000001

try {
    [CollectionPowerRequest]::SetThreadExecutionState($continuous -bor $systemRequired) | Out-Null
    while (Get-Process -Id $MonitoredPid -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds 30
    }
}
finally {
    [CollectionPowerRequest]::SetThreadExecutionState($continuous) | Out-Null
}
