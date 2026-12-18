package ChainFilter;
use strict; use warnings;
# Records [ref_start,ref_end,oriented_inst_start,oriented_inst_end,score,index].
sub best_chain {
 my ($rows)=@_; return (0,[]) unless @$rows;
 my @a=sort {$a->[0]<=>$b->[0] || $a->[1]<=>$b->[1] || $a->[5]<=>$b->[5]} @$rows;
 my (@d,@paths); my ($best,$path)=(-1,[]);
 for my $i (0..$#a) {
  $d[$i]=$a[$i][4]; $paths[$i]=[$a[$i][5]];
  for my $j (0..$i-1) {
   next unless $a[$j][1]<$a[$i][0] && $a[$j][3]<$a[$i][2];
   if ($d[$j]+$a[$i][4]>$d[$i]) {$d[$i]=$d[$j]+$a[$i][4];$paths[$i]=[@{$paths[$j]},$a[$i][5]];}
  }
  if ($d[$i]>$best) {($best,$path)=($d[$i],$paths[$i]);}
 }
 return ($best,$path);
}
sub filter {
 my ($col,$subject_ref,$phase)=@_;my %groups;my %keep;
 for my $i (0..$col->size()-1) {
  my $h=$col->get($i);
  my ($ref,$inst,$rs,$re,$is,$ie)=$subject_ref?
   ($h->getSubjName(),$h->getQueryName(),$h->getSubjStart(),$h->getSubjEnd(),$h->getQueryStart(),$h->getQueryEnd()):
   ($h->getQueryName(),$h->getSubjName(),$h->getQueryStart(),$h->getQueryEnd(),$h->getSubjStart(),$h->getSubjEnd());
  next if $ref eq $inst;
  ($rs,$re)=($re,$rs) if $rs>$re;($is,$ie)=($ie,$is) if $is>$ie;
  my $ori=$h->getOrientation() eq 'C'?'C':'+';
  ($is,$ie)=(-$ie,-$is) if $ori eq 'C';
  push @{$groups{"$ref\t$inst"}{$ori}},[$rs,$re,$is,$ie,$h->getScore(),$i];
 }
 open my $audit,'>>','chain_audit.tsv' or die $!;
 for my $g (sort keys %groups) {
  my ($best,$path,$orientation)=(-1,[],undef);
  for my $ori (sort keys %{$groups{$g}}) {
   my ($score,$p)=best_chain($groups{$g}{$ori});
   if ($score>$best) {($best,$path,$orientation)=($score,$p,$ori);}
  }
  $keep{$_}=1 for @$path;
  for my $ori (sort keys %{$groups{$g}}) {for my $r (@{$groups{$g}{$ori}}) {
   print $audit join("\t",$phase,$g,$ori,@$r,($keep{$r->[5]}?'keep':'drop'))."\n";
  }}
 }
 close $audit;my $before=$col->size();
 for (my $i=$before-1;$i>=0;$i--) {$col->remove($i) unless $keep{$i};}
 print "CHAIN phase=$phase before=$before after=".$col->size()."\n";
}
1;
