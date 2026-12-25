#!/usr/bin/env perl
use strict;
use warnings;
use IO::Socket::INET;

$| = 1;
my $socket = IO::Socket::INET->new(
    LocalAddr => '0.0.0.0',
    LocalPort => 123,
    Proto => 'udp',
    ReuseAddr => 1,
) or die "failed to bind panorama NTP responder: $!\n";
print "panorama NTP responder listening on UDP 123\n";

while (1) {
    my $request = '';
    my $peer = $socket->recv($request, 64, 0);
    next unless defined($peer) && length($request) >= 48;
    my $poll = ord(substr($request, 2, 1));
    $poll = 4 if $poll < 3 || $poll > 17;
    my $ntp_seconds = time() + 2208988800;
    my $timestamp = pack('N N', $ntp_seconds, 0);
    my $originate = substr($request, 40, 8);
    my $header = pack('C C C C N N', 0x24, 1, $poll, 0xec, 0, 0) . 'LOCL';
    $socket->send(
        $header . $timestamp . $originate . $timestamp . $timestamp,
        0,
        $peer,
    );
}
